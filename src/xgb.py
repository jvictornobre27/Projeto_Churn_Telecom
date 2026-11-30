"""Motor do XGBoost: carga dos dados, treino com parada antecipada, previsão e busca com Optuna.

O notebook `06_xgboost.ipynb` só CHAMA este módulo. Segue as mesmas regras do MLP (`src/mlp.py`):
- Escolhas (hiperparâmetros, variante, etapa) usam SÓ o KS de validação (desempate: AUROC de validação).
  O teste só é carregado com `incluir_teste=True`, para registro.
- Busca de hiperparâmetros apenas no Fold 1; a configuração escolhida é retreinada nos Folds 1, 2 e 3
  com 3 sementes (`subsample`/`colsample_bytree` < 1 tornam o treino aleatório).
- Parada antecipada pela log-loss de validação (deviance, como no slide), paciência 20.

Variantes de entrada:
- `arvore`: categóricas como texto -> tipo `category` do pandas (suporte nativo do XGBoost).
  As categorias são aprendidas SÓ no treino do fold; categoria nova em val/teste vira ausente.
- `neural`: one-hot + Min-Max (a escala não muda nada para árvores; serve para comparar a codificação).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as cfg
from .metrics import evaluate_sets, ks_score
from .preprocess import load_preprocessed

MODELO = "xgboost"
PACIENCIA = 20
MAX_ARVORES = 2000
OPTUNA_DIR = cfg.ROOT / "models" / "optuna"   # `models/` não vai para o Git


@dataclass
class XGBConfig:
    """Hiperparâmetros. O padrão (BASELINE) são os valores padrão da biblioteca."""
    learning_rate: float = 0.3
    max_depth: int = 6
    min_child_weight: float = 1.0     # equivalente ao min_samples_leaf do slide (peso mínimo por folha)
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    gamma: float = 0.0                # ganho mínimo para dividir um nó
    reg_lambda: float = 1.0           # regularização L2
    reg_alpha: float = 0.0            # regularização L1
    max_arvores: int = MAX_ARVORES    # teto; o número real sai da parada antecipada
    paciencia: int = PACIENCIA


BASELINE = XGBConfig()


def config_to_dict(c: XGBConfig) -> dict:
    return asdict(c)


_INTEIROS = ("max_depth", "max_arvores", "paciencia")


def config_from_dict(d: dict) -> XGBConfig:
    """Reconstrói a configuração (tabelas do pandas transformam inteiros em float; aqui voltam a int)."""
    kw = {k: d[k] for k in XGBConfig.__dataclass_fields__ if k in d}
    return XGBConfig(**{k: int(v) if k in _INTEIROS else float(v) for k, v in kw.items()})


def save_config(c: XGBConfig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config_to_dict(c), indent=2), encoding="utf-8")
    return path


def load_config(path: Path) -> XGBConfig:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# Dados
def _categorias_do_treino(X_tr: pd.DataFrame) -> dict:
    return {c: sorted(X_tr[c].astype(str).unique()) for c in cfg.CATEGORICAL_COLS if c in X_tr.columns}


def _como_category(X: pd.DataFrame, cats: dict) -> pd.DataFrame:
    X = X.copy()
    for c, valores in cats.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=valores)
    return X


def load_xy(fold: int, variante: str, conjuntos=("treino", "validacao")) -> dict:
    """{conjunto: (X, y)}. Por padrão NÃO carrega o teste.

    Na variante `arvore`, as categorias vêm só do treino do fold (mesmo se o treino não for pedido).
    """
    data = {c: load_preprocessed(fold, c, variante) for c in conjuntos}
    if variante == "arvore":
        X_tr = data["treino"][0] if "treino" in data else load_preprocessed(fold, "treino", variante)[0]
        cats = _categorias_do_treino(X_tr)
        data = {c: (_como_category(X, cats), y) for c, (X, y) in data.items()}
    return data


# Treino e previsão
@dataclass
class FitResult:
    model: object
    melhor_iteracao: int
    n_arvores: int


def fit(X_tr, y_tr, X_va, y_va, config: XGBConfig = BASELINE, seed: int = cfg.SEED,
        device: str = "cpu") -> FitResult:
    """Treina com parada antecipada na log-loss de validação e guarda a melhor iteração."""
    from xgboost import XGBClassifier

    model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=device,
        enable_categorical=True, n_estimators=config.max_arvores,
        early_stopping_rounds=config.paciencia, learning_rate=config.learning_rate,
        max_depth=config.max_depth, min_child_weight=config.min_child_weight,
        subsample=config.subsample, colsample_bytree=config.colsample_bytree, gamma=config.gamma,
        reg_lambda=config.reg_lambda, reg_alpha=config.reg_alpha, random_state=seed, n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return FitResult(model, int(model.best_iteration), int(model.best_iteration) + 1)


def predict_proba(model, X) -> np.ndarray:
    """Probabilidade de churn usando as árvores até a melhor iteração (todas, se não houve parada antecipada)."""
    try:
        n = int(model.best_iteration) + 1
    except AttributeError:
        return model.predict_proba(X)[:, 1]
    return model.predict_proba(X, iteration_range=(0, n))[:, 1]


def fit_fixo(X, y, config: XGBConfig, n_arvores: int, seed: int = cfg.SEED, device: str = "cpu"):
    """Treina com número fixo de árvores, sem parada antecipada (usado no retreino do E4)."""
    from xgboost import XGBClassifier

    model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=device,
        enable_categorical=True, n_estimators=int(n_arvores), learning_rate=config.learning_rate,
        max_depth=config.max_depth, min_child_weight=config.min_child_weight,
        subsample=config.subsample, colsample_bytree=config.colsample_bytree, gamma=config.gamma,
        reg_lambda=config.reg_lambda, reg_alpha=config.reg_alpha, random_state=seed, n_jobs=-1,
    )
    model.fit(X, y, verbose=False)
    return model


def avaliar_configuracao(config: XGBConfig, variante: str, fold: int, seeds=(cfg.SEED,),
                         etapa: str = "E0_baseline", obs: str = "", incluir_teste: bool = True,
                         device: str = "cpu"):
    """Treina em cada semente e devolve (DataFrame no formato de `src.metrics`, saídas por semente)."""
    data = load_xy(fold, variante, cfg.SET_NAMES if incluir_teste else ("treino", "validacao"))
    (X_tr, y_tr), (X_va, y_va) = data["treino"], data["validacao"]
    frames, saidas = [], {}
    for s in seeds:
        r = fit(X_tr, y_tr, X_va, y_va, config, seed=s, device=device)
        scores = {c: (y, predict_proba(r.model, X)) for c, (X, y) in data.items()}
        hp = {**config_to_dict(config), "n_arvores": r.n_arvores}
        frames.append(evaluate_sets(MODELO, variante, fold, scores, hiperparametros=hp, obs=obs,
                                    etapa=etapa, semente=s))
        saidas[s] = {"fit": r, "scores": scores}
    return pd.concat(frames, ignore_index=True), saidas


# Busca de hiperparâmetros com Optuna
# Espaços de busca. "padrao" é o usado nas etapas já registradas (NÃO mudar, para manter a comparação).
# "amplo" estende os limites onde as melhores tentativas encostaram (profundidade 8, colsample ~0,4) e
# serve para testar se a busca estava limitada pelo espaço. Cada espaço tem seu próprio estudo Optuna.
ESPACOS = {
    "padrao": {"max_depth": (2, 8), "colsample_bytree": (0.4, 1.0), "learning_rate": (0.005, 0.3)},
    "amplo": {"max_depth": (2, 12), "colsample_bytree": (0.2, 1.0), "learning_rate": (0.003, 0.3)},
}


def suggest_config(trial, espaco: str = "padrao") -> XGBConfig:
    """Espaço do slide de Gradient Boosting: taxa de aprendizagem, nº de árvores (parada antecipada),
    subsample, peso mínimo por folha, profundidade máxima, mais amostragem de colunas e regularização."""
    e = ESPACOS[espaco]
    return XGBConfig(
        learning_rate=trial.suggest_float("learning_rate", *e["learning_rate"], log=True),
        max_depth=trial.suggest_int("max_depth", *e["max_depth"]),
        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", *e["colsample_bytree"]),
        gamma=trial.suggest_float("gamma", 1e-3, 5.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    )


def make_objective(variante: str, fold: int = 1, seed: int = cfg.SEED, device: str = "cpu",
                   espaco: str = "padrao", seeds_obj: tuple | None = None):
    """Maximiza o KS de VALIDAÇÃO. Só treino e validação são lidos.

    `seeds_obj` (ex.: (42, 43, 44)) treina cada tentativa com várias sementes e usa o KS MÉDIO como objetivo.
    Isso reduz a "maldição do vencedor" (escolher a configuração que teve sorte de semente), ao custo de
    treinar `len(seeds_obj)` vezes por tentativa. Padrão: uma semente só (como nas etapas já registradas).
    """
    (X_tr, y_tr), (X_va, y_va) = load_xy(fold, variante).values()
    seeds_obj = tuple(seeds_obj) if seeds_obj else (seed,)

    def objective(trial):
        c = suggest_config(trial, espaco)
        ks, auc, arv = [], [], []
        for s in seeds_obj:
            r = fit(X_tr, y_tr, X_va, y_va, c, seed=s, device=device)
            p = predict_proba(r.model, X_va)
            ks.append(ks_score(y_va, p))
            auc.append(roc_auc_score(y_va, p))
            arv.append(r.n_arvores)
        trial.set_user_attr("val_auroc", float(np.mean(auc)))
        trial.set_user_attr("n_arvores", int(round(np.mean(arv))))
        trial.set_user_attr("config", config_to_dict(c))
        return float(np.mean(ks))

    return objective


def _nome_estudo(variante: str, fold: int, espaco: str, seeds_obj) -> str:
    """Nome do estudo/arquivos. O padrão (espaço "padrao", 1 semente) mantém os nomes antigos."""
    sufixo = ("" if espaco == "padrao" else f"_{espaco}") + (f"_s{len(seeds_obj)}" if seeds_obj and len(seeds_obj) > 1 else "")
    return f"{MODELO}_{variante}_fold{fold}{sufixo}"


def run_study(variante: str, n_trials: int = 100, fold: int = 1, seed: int = cfg.SEED,
              device: str = "cpu", storage_dir: Path = OPTUNA_DIR, mostrar_progresso: bool = True,
              timeout: float | None = None, espaco: str = "padrao", seeds_obj: tuple | None = None):
    """Cria (ou RETOMA) o estudo em SQLite e roda até completar `n_trials` tentativas no total."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    nome = _nome_estudo(variante, fold, espaco, seeds_obj)
    storage = f"sqlite:///{(storage_dir / (nome + '.db')).as_posix()}"
    try:
        feitas = len(optuna.load_study(study_name=nome, storage=storage).trials)
    except KeyError:
        feitas = 0
    study = optuna.create_study(study_name=nome, storage=storage, load_if_exists=True,
                                direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed + feitas))
    faltam = n_trials - len(study.trials)
    if faltam > 0:
        study.optimize(make_objective(variante, fold, seed, device, espaco, seeds_obj), n_trials=faltam,
                       timeout=timeout, show_progress_bar=mostrar_progresso)
    return study


def trials_table(study) -> pd.DataFrame:
    """Tentativas concluídas (KS/AUROC de validação, nº de árvores, configuração), da melhor para a pior."""
    rows = [{"trial": t.number, "val_ks": t.value, "val_auroc": t.user_attrs["val_auroc"],
             "n_arvores": t.user_attrs["n_arvores"], **t.user_attrs["config"]}
            for t in study.trials if t.state.name == "COMPLETE"]
    return pd.DataFrame(rows).sort_values(["val_ks", "val_auroc"], ascending=False).reset_index(drop=True)


def reavaliar_candidatas(study, variante: str, k: int = 5, seeds=(42, 43, 44), fold: int = 1,
                         device: str = "cpu"):
    """Reavalia as k melhores tentativas com várias sementes (só validação) e escolhe a de maior KS médio."""
    top = trials_table(study).head(k)
    (X_tr, y_tr), (X_va, y_va) = load_xy(fold, variante).values()
    linhas, configs = [], {}
    for _, row in top.iterrows():
        c = config_from_dict(row.to_dict())
        ks, auc = [], []
        for s in seeds:
            p = predict_proba(fit(X_tr, y_tr, X_va, y_va, c, seed=s, device=device).model, X_va)
            ks.append(ks_score(y_va, p))
            auc.append(roc_auc_score(y_va, p))
        linhas.append({"trial": int(row["trial"]), "ks_trial_original": row["val_ks"],
                       "val_ks_media": float(np.mean(ks)), "val_ks_dp": float(np.std(ks, ddof=1)),
                       "val_auroc_media": float(np.mean(auc)), "sementes": len(ks)})
        configs[int(row["trial"])] = c
    tab = (pd.DataFrame(linhas).sort_values(["val_ks_media", "val_auroc_media"], ascending=False)
           .reset_index(drop=True))
    return tab, configs[int(tab.loc[0, "trial"])]


def export_trials(study, variante: str, fold: int = 1, out_dir: Path = cfg.REPORTS_TABLES,
                  espaco: str = "padrao", seeds_obj: tuple | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"optuna_{_nome_estudo(variante, fold, espaco, seeds_obj)}_trials.csv"
    trials_table(study).to_csv(path, index=False)
    return path


def etapa_busca(variante: str, etapa: str, n_trials: int = 100, fold: int = 1, k: int = 5,
                seeds_rerank=(42, 43, 44), seeds_registro=(42, 43, 44), device: str = "cpu",
                timeout: float | None = None, storage_dir: Path = OPTUNA_DIR,
                out_dir: Path = cfg.REPORTS_TABLES, mostrar_progresso: bool = True,
                espaco: str = "padrao", seeds_obj: tuple | None = None) -> dict:
    """Optuna (KS de validação) -> reavalia as k melhores com 3 sementes -> salva a escolhida
    (`xgboost_melhor_<variante>[_<espaco>][_s3].json`) -> registra a etapa (o teste entra só no registro).

    `espaco="amplo"` e `seeds_obj=(42, 43, 44)` são opcionais (ver `ESPACOS` e `make_objective`); com os
    padrões o comportamento é o das etapas já registradas."""
    from .metrics import save_results

    out_dir = Path(out_dir)
    study = run_study(variante, n_trials, fold, device=device, storage_dir=storage_dir,
                      mostrar_progresso=mostrar_progresso, timeout=timeout, espaco=espaco, seeds_obj=seeds_obj)
    export_trials(study, variante, fold, out_dir, espaco, seeds_obj)
    ranking, melhor = reavaliar_candidatas(study, variante, k, seeds_rerank, fold, device)
    sufixo = _nome_estudo(variante, fold, espaco, seeds_obj).removeprefix(f"{MODELO}_{variante}_fold{fold}")
    save_config(melhor, out_dir / f"{MODELO}_melhor_{variante}{sufixo}.json")
    obs = f"melhor de {len(study.trials)} tentativas Optuna; escolha por KS de validação"
    res, saidas = avaliar_configuracao(melhor, variante, fold, seeds_registro, etapa=etapa, obs=obs,
                                       device=device)
    save_results(res, out_dir)
    return {"study": study, "ranking": ranking, "config": melhor, "resultados": res, "saidas": saidas}


def melhor_etapa(results: pd.DataFrame, etapas, fold: int = 1):
    """Entre as `etapas`, a de maior KS MÉDIO de VALIDAÇÃO no fold (desempate AUROC). Nunca olha o teste."""
    d = results[(results["modelo"] == MODELO) & (results["fold"] == fold)
                & (results["conjunto"] == "validacao") & (results["etapa"].isin(list(etapas)))]
    if d.empty:
        raise ValueError(f"sem resultados de validação para {list(etapas)} no fold {fold}")
    tab = (d.groupby(["etapa", "variante"])[["ks", "auroc"]].mean().reset_index()
           .sort_values(["ks", "auroc"], ascending=False).reset_index(drop=True))
    return tab.loc[0, "etapa"], tab.loc[0, "variante"], tab


def etapa_final(config: XGBConfig, variante: str, etapa: str = "E3_final_4folds", folds=tuple(range(1, cfg.K_FOLDS + 1)),
                seeds=(42, 43, 44), device: str = "cpu", out_dir: Path = cfg.REPORTS_TABLES,
                salvar_pred: bool = True, bag: bool = True):
    """Retreina a configuração escolhida em cada fold e semente e registra tudo."""
    from .metrics import save_results

    frames, saidas = [], {}
    for f in folds:
        res, s = avaliar_configuracao(config, variante, f, seeds, etapa=etapa, device=device,
                                      obs="configuração escolhida no Fold 1, retreinada neste fold")
        frames.append(res)
        saidas[f] = s
    df = pd.concat(frames, ignore_index=True)
    save_results(df, out_dir)
    if salvar_pred or bag:
        from . import predicoes
        if salvar_pred:   # probabilidades de validação/teste -> reports/predictions/ (ensembles, KS fora da amostra, IC)
            for f, s in saidas.items():
                predicoes.salvar_predicoes(MODELO, etapa, variante, f, s)
        if bag:           # média das sementes como etapa própria: <etapa>_bag
            predicoes.registrar_bag(MODELO, variante, etapa, saidas, out_dir)
    return df, saidas


# E4: mais dados no modelo final
# A validação serve para escolher a configuração e o número de árvores (parada antecipada). Depois
# dessas escolhas ela pode virar dado de treino: o modelo final aprende com 75% da base em vez de 50%.
# O teste continua fora de tudo.
def _linhas(a, mascara):
    return a[mascara].reset_index(drop=True) if hasattr(a, "iloc") else np.asarray(a)[mascara]


def _juntar(a, b):
    if hasattr(a, "iloc"):
        return pd.concat([a, b], ignore_index=True)
    return np.concatenate([np.asarray(a), np.asarray(b)])


def _ids(fold: int, conjunto: str) -> pd.DataFrame:
    ids = pd.read_csv(cfg.DATA_PROCESSED / "ids_origem.csv")
    return ids[(ids["fold"] == fold) & (ids["conjunto"] == conjunto)].reset_index(drop=True)


def curva_aprendizagem(config: XGBConfig, variante: str, fracoes=(0.25, 0.5, 0.75, 1.0),
                       folds=tuple(range(1, cfg.K_FOLDS + 1)), seeds=(42, 43, 44), device: str = "cpu",
                       seed_amostra: int = 0) -> pd.DataFrame:
    """KS de validação (só clientes reais) treinando com uma fração dos clientes do treino.

    As cópias de cada cliente vão junto com ele. As frações são encaixadas (os clientes de 25% estão
    dentro dos de 50%, e assim por diante). A validação é sempre a mesma.
    """
    linhas = []
    for f in folds:
        d = load_xy(f, variante, ("treino", "validacao"))
        (X_tr, y_tr), (X_va, y_va) = d["treino"], d["validacao"]
        cli = _ids(f, "treino")["id_origem"].to_numpy()
        real_va = ~_ids(f, "validacao")["repetido"].to_numpy(dtype=bool)
        X_m, y_m = _linhas(X_va, real_va), _linhas(y_va, real_va)
        ordem = np.random.default_rng(seed_amostra + f).permutation(np.unique(cli))
        for frac in fracoes:
            manter = np.isin(cli, ordem[: int(round(frac * len(ordem)))])
            X_f, y_f = _linhas(X_tr, manter), _linhas(y_tr, manter)
            for s in seeds:
                r = fit(X_f, y_f, X_va, y_va, config, seed=s, device=device)
                linhas.append({"fracao_treino": frac, "fold": f, "semente": s, "n_arvores": r.n_arvores,
                               "ks_val": ks_score(y_m, predict_proba(r.model, X_m))})
    return pd.DataFrame(linhas)


def checar_retreino(config: XGBConfig, variante: str, folds=tuple(range(1, cfg.K_FOLDS + 1)),
                    seeds=(42, 43, 44), device: str = "cpu", seed_metades: int = 0) -> pd.DataFrame:
    """Testa o retreino SEM usar o teste.

    A validação de cada fold é dividida em duas metades por cliente (as cópias ficam do mesmo lado do
    original). Uma metade faz o papel da validação (parada antecipada) e a outra o papel do teste (só
    clientes reais). Compara o modelo treinado só no treino com o modelo retreinado em treino + metade
    usada, com o mesmo número de árvores. Depois as metades trocam de papel.
    """
    linhas = []
    for f in folds:
        d = load_xy(f, variante, ("treino", "validacao"))
        (X_tr, y_tr), (X_va, y_va) = d["treino"], d["validacao"]
        ids_va = _ids(f, "validacao")
        real = ~ids_va["repetido"].to_numpy(dtype=bool)
        clientes = np.sort(ids_va["id_origem"].unique())
        rng = np.random.default_rng(seed_metades)
        em_a = ids_va["id_origem"].isin(rng.permutation(clientes)[: len(clientes) // 2]).to_numpy()
        for nome, usada in (("A", em_a), ("B", ~em_a)):
            medida = ~usada & real
            X_u, y_u = _linhas(X_va, usada), _linhas(y_va, usada)
            X_m, y_m = _linhas(X_va, medida), _linhas(y_va, medida)
            X_j, y_j = _juntar(X_tr, X_u), _juntar(y_tr, y_u)
            for s in seeds:
                r = fit(X_tr, y_tr, X_u, y_u, config, seed=s, device=device)
                m = fit_fixo(X_j, y_j, config, r.n_arvores, seed=s, device=device)
                linhas.append({"fold": f, "metade_usada": nome, "semente": s, "n_arvores": r.n_arvores,
                               "ks_so_treino": ks_score(y_m, predict_proba(r.model, X_m)),
                               "ks_retreino": ks_score(y_m, predict_proba(m, X_m))})
    t = pd.DataFrame(linhas)
    t["ganho"] = t["ks_retreino"] - t["ks_so_treino"]
    return t


def etapa_retreino(config: XGBConfig, variante: str, etapa: str = "E4_retreino_4folds",
                   folds=tuple(range(1, cfg.K_FOLDS + 1)), seeds=(42, 43, 44), device: str = "cpu",
                   out_dir: Path = cfg.REPORTS_TABLES, salvar_pred: bool = True):
    """Para cada fold e semente: parada antecipada na validação para achar o número de árvores, depois
    retreino em treino + validação com esse número. Registra treino (treino + validação) e teste.
    Não há KS de validação nesta etapa, porque a validação entrou no treino."""
    from .metrics import save_results

    frames, saidas = [], {}
    for f in folds:
        data = load_xy(f, variante, cfg.SET_NAMES)
        (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data["treino"], data["validacao"], data["teste"]
        X_tv, y_tv = _juntar(X_tr, X_va), _juntar(y_tr, y_va)
        saidas[f] = {}
        for s in seeds:
            r = fit(X_tr, y_tr, X_va, y_va, config, seed=s, device=device)
            m = fit_fixo(X_tv, y_tv, config, r.n_arvores, seed=s, device=device)
            scores = {"treino": (y_tv, predict_proba(m, X_tv)), "teste": (y_te, predict_proba(m, X_te))}
            hp = {**config_to_dict(config), "n_arvores": r.n_arvores}
            frames.append(evaluate_sets(MODELO, variante, f, scores, hiperparametros=hp, etapa=etapa, semente=s,
                                        obs="retreino em treino + validação com o número de árvores da parada antecipada"))
            saidas[f][s] = {"model": m, "n_arvores": r.n_arvores, "scores": scores}
    df = pd.concat(frames, ignore_index=True)
    save_results(df, out_dir)
    if salvar_pred:   # só o teste: a validação entrou no treino
        from . import predicoes
        for f, s in saidas.items():
            predicoes.salvar_predicoes(MODELO, etapa, variante, f, {k: {"scores": {"teste": v["scores"]["teste"]}}
                                                                   for k, v in s.items()})
    return df, saidas


def importancia(model, top: int = 15) -> pd.Series:
    """Importância por ganho médio (quanto cada variável reduz a perda quando é usada numa divisão)."""
    imp = pd.Series(model.get_booster().get_score(importance_type="gain"))
    return imp.sort_values(ascending=False).head(top)


def plot_importancia(model, top: int = 15, titulo: str = "XGBoost: importância (ganho)", ax=None):
    import matplotlib.pyplot as plt

    imp = importancia(model, top)[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.35 * len(imp) + 1.2), layout="constrained")
    ax.barh(imp.index, imp.values, color="tab:blue")
    ax.set(title=titulo, xlabel="ganho médio")
    ax.grid(alpha=0.3, axis="x")
    return ax.figure
