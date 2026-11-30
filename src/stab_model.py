"""Motor do STab (Spatial-Tabular Transformer) como ensinado nos slides da disciplina.

O notebook `11_stab.ipynb` só CHAMA este módulo; a lógica fica aqui, no mesmo padrão do `mlp.py`.
NÃO é o STab do paper (Voskou et al., com blocos LWTA) nem um encoder Transformer padrão.

Arquitetura (slides):
  1. Tokenização por coluna: numérica -> Linear(1 -> d) PRÓPRIO de cada coluna (W_j, b_j);
     categórica -> Embedding(card_j, d). Soma de uma codificação de posição aprendida por coluna.
     NÃO há token [CLS]: só os tokens das variáveis.
  2. Self-attention multi-cabeça entre as colunas (com residual + LayerNorm).
  3. Spatial Channel Modulator (substitui o FFN do Transformer):
        H(x_i) = W2 · GELU(W1 · x_i + b1) + b2                      (d -> ffn_mult*d -> d, compartilhado)
        s_i    = sigmoid(W_s · Pool(Z) + b_s)  em (0,1)^d            (gate por token, vindo do resumo global)
        y_i    = s_i ⊙ H(x_i) + x_i                                  (residual)
  4. LayerNorm.
  5. Spatial Flattening: concatena os n tokens -> vetor de n·d.
  6. Cabeça MLP (n·d -> mlp_oculta -> 1): 1 logit; P(churn) = sigmoid(logit).

Lacunas dos slides que fechamos por INTERPRETAÇÃO (documentar no registro do processo):
  - gate por token: Linear(pool_dim -> n·d) aplicado ao Pool(Z) e remodelado para (n, d);
  - Pool(Z): média sobre os tokens (padrão); `max` e `mean_max` entram na busca;
  - LayerNorm: logo depois do modulador (como nos slides); a atenção usa residual + LayerNorm padrão.

Decisões do projeto (as mesmas do MLP, para a comparação ser justa):
- Entrada: variante `arvore` (19 colunas; categóricas como texto). As 3 numéricas são escaladas por Min-Max
  e as 16 categóricas viram índices, ambos ajustados SOMENTE no treino do fold. Categoria nunca vista -> índice 0.
- Perda é HIPERPARÂMETRO: "cross_entropy" (BCE sobre o logit) ou "mse" (sobre a probabilidade).
- Parada antecipada: perda de VALIDAÇÃO, paciência 20, máx. 10.000 épocas; restaura os pesos da melhor época.
- Seleção: KS de validação (desempate: AUROC). O TESTE nunca é carregado na busca nem no reranqueamento.
- Sem validação cruzada interna (o treino tem linhas repetidas pelo oversampling): usamos a validação fixa do fold.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
import torch.nn.functional as F

from . import config as cfg
from .metrics import evaluate_sets, ks_score
from .mlp import melhor_etapa as _melhor_etapa_mlp, plot_history, set_seed  # reaproveita o que é igual
from .preprocess import load_preprocessed

VARIANTE = "arvore"
MODELO = "stab"
POOLINGS = ("mean", "max", "mean_max")
LOSSES = ("cross_entropy", "mse")
MAX_EPOCAS = 10_000
PACIENCIA = 20
MIN_DELTA = 1e-4
LIMIAR_SLIDE = 0.30                       # regra de decisão do exemplo dos slides (só para confusão/recall)
OPTUNA_DIR = cfg.ROOT / "models" / "optuna"


# Configuração (hiperparâmetros)
@dataclass
class STabConfig:
    """Hiperparâmetros do STab. O padrão (E0) é um modelo pequeno e neutro, antes de qualquer busca."""
    d_model: int = 16
    n_heads: int = 2
    profundidade: int = 1             # nº de blocos (atenção + modulador)
    dropout: float = 0.1
    ffn_mult: int = 4                 # H: d -> ffn_mult*d -> d (slide: 3 -> 12 -> 3)
    gate: bool = True                 # False = ablação (sem gate: s = 1, vira um FFN comum)
    pooling: str = "mean"             # mean | max | mean_max
    mlp_oculta: int = 16              # cabeça: (n·d) -> 16 -> 1 (como no slide)
    perda: str = "cross_entropy"      # cross_entropy | mse
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epocas: int = MAX_EPOCAS
    paciencia: int = PACIENCIA
    min_delta: float = MIN_DELTA

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model ({self.d_model}) deve ser divisível por n_heads ({self.n_heads})")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling={self.pooling!r} inválido; use {POOLINGS}")
        if self.perda not in LOSSES:
            raise ValueError(f"perda={self.perda!r} inválida; use {LOSSES}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout deve estar em [0, 1)")


BASELINE = STabConfig()


def config_to_dict(c: STabConfig) -> dict:
    return asdict(c)


def config_from_dict(d: dict) -> STabConfig:
    return STabConfig(**{k: v for k, v in d.items() if k in STabConfig.__dataclass_fields__})


def save_config(c: STabConfig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config_to_dict(c), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_config(path: Path) -> STabConfig:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# Rede
class Tokenizador(nn.Module):
    """Cada coluna vira um token de tamanho d: Linear(1->d) próprio (numéricas) ou Embedding (categóricas)."""

    def __init__(self, n_num: int, cardinalidades: list[int], d: int):
        super().__init__()
        self.n_num = n_num
        self.W = nn.Parameter(torch.empty(n_num, d).uniform_(-1.0, 1.0))   # fan_in = 1
        self.b = nn.Parameter(torch.zeros(n_num, d))
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c in cardinalidades])
        self.pos = nn.Parameter(torch.randn(1, n_num + len(cardinalidades), d) * 0.02)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        partes = [x_num.unsqueeze(-1) * self.W + self.b]                    # (B, n_num, d)
        if len(self.emb):
            partes.append(torch.stack([e(x_cat[:, j]) for j, e in enumerate(self.emb)], dim=1))
        return torch.cat(partes, dim=1) + self.pos                           # (B, n, d)


class BlocoSTab(nn.Module):
    """Atenção entre colunas + Spatial Channel Modulator + LayerNorm."""

    def __init__(self, n_tokens: int, c: STabConfig):
        super().__init__()
        d = c.d_model
        self.n_tokens, self.d, self.pooling, self.usa_gate = n_tokens, d, c.pooling, c.gate
        self.attn = nn.MultiheadAttention(d, c.n_heads, dropout=c.dropout, batch_first=True)
        self.norm_attn = nn.LayerNorm(d)
        self.drop = nn.Dropout(c.dropout)
        self.H = nn.Sequential(nn.Linear(d, c.ffn_mult * d), nn.GELU(), nn.Dropout(c.dropout),
                               nn.Linear(c.ffn_mult * d, d))
        if c.gate:
            pool_dim = d * (2 if c.pooling == "mean_max" else 1)
            self.gate = nn.Linear(pool_dim, n_tokens * d)
        self.norm_mod = nn.LayerNorm(d)
        self.ultimo_gate = None              # (B, n, d); guardado só se `registrar_gate` for True
        self.registrar_gate = False

    def _pool(self, z: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return z.mean(dim=1)
        if self.pooling == "max":
            return z.max(dim=1).values
        return torch.cat([z.mean(dim=1), z.max(dim=1).values], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(x, x, x, need_weights=False)
        z = self.norm_attn(x + self.drop(a))                                # Z: tokens contextualizados
        h = self.H(z)                                                       # H(x_i)
        if self.usa_gate:
            s = torch.sigmoid(self.gate(self._pool(z))).view(-1, self.n_tokens, self.d)   # s_i em (0,1)^d
            if self.registrar_gate:
                self.ultimo_gate = s.detach()
            h = s * h
        return self.norm_mod(z + h)                                         # y_i = s_i ⊙ H(x_i) + x_i, depois LayerNorm


class STab(nn.Module):
    def __init__(self, n_num: int, cardinalidades: list[int], c: STabConfig):
        super().__init__()
        n = n_num + len(cardinalidades)
        self.tok = Tokenizador(n_num, cardinalidades, c.d_model)
        self.blocos = nn.ModuleList([BlocoSTab(n, c) for _ in range(c.profundidade)])
        self.cabeca = nn.Sequential(nn.Linear(n * c.d_model, c.mlp_oculta), nn.ReLU(),
                                    nn.Dropout(c.dropout), nn.Linear(c.mlp_oculta, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x = self.tok(x_num, x_cat)
        for b in self.blocos:
            x = b(x)
        return self.cabeca(x.flatten(1)).squeeze(-1)                        # Spatial Flattening -> logit

    def registrar_gates(self, ligado: bool = True) -> None:
        for b in self.blocos:
            b.registrar_gate = ligado


# Dados: Min-Max das numéricas e índices das categóricas, ajustados SÓ no treino
@dataclass
class Codificador:
    minimo: dict
    amplitude: dict
    categorias: dict                       # coluna -> lista de categorias (índice = posição + 1; 0 = desconhecida)

    @property
    def cardinalidades(self) -> list[int]:
        return [len(self.categorias[c]) + 1 for c in cfg.CATEGORICAL_COLS]

    @classmethod
    def ajustar(cls, df: pd.DataFrame) -> "Codificador":
        num = df[cfg.NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
        minimo = num.min().to_dict()
        amplitude = {c: float(num[c].max() - num[c].min()) or 1.0 for c in cfg.NUMERIC_COLS}
        categorias = {c: sorted(df[c].astype(str).unique().tolist()) for c in cfg.CATEGORICAL_COLS}
        return cls(minimo, amplitude, categorias)

    def transformar(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        num = df[cfg.NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
        x_num = np.stack([((num[c] - self.minimo[c]) / self.amplitude[c]).to_numpy() for c in cfg.NUMERIC_COLS], axis=1)
        cols = []
        for c in cfg.CATEGORICAL_COLS:
            idx = {v: i + 1 for i, v in enumerate(self.categorias[c])}
            cols.append(df[c].astype(str).map(idx).fillna(0).astype(int).to_numpy())
        return x_num.astype(np.float32), np.stack(cols, axis=1).astype(np.int64)


def load_xy(fold: int, conjuntos=("treino", "validacao")) -> dict:
    """{conjunto: (x_num, x_cat, y)} da variante `arvore`, codificado com estatísticas do TREINO do fold.

    Por padrão NÃO carrega o teste. O treino é sempre lido para ajustar o codificador.
    """
    bruto = {c: load_preprocessed(fold, c, VARIANTE) for c in dict.fromkeys(("treino", *conjuntos))}
    cod = Codificador.ajustar(bruto["treino"][0])
    saida = {}
    for c in conjuntos:
        X, y = bruto[c]
        x_num, x_cat = cod.transformar(X)
        if not np.isfinite(x_num).all():
            raise ValueError(f"NaN/inf nas numéricas de {c} (fold {fold})")
        saida[c] = (x_num, x_cat, np.asarray(y).ravel())
    saida["_cardinalidades"] = cod.cardinalidades
    return saida


# Treino
def _loss_fn(nome: str):
    if nome == "cross_entropy":
        return lambda logit, y: F.binary_cross_entropy_with_logits(logit, y)
    return lambda logit, y: F.mse_loss(torch.sigmoid(logit), y)


@dataclass
class FitResult:
    model: nn.Module
    history: pd.DataFrame      # por época: treino_loss, val_loss, val_ks
    best_epoch: int
    best_val_loss: float
    n_epocas: int
    parou_cedo: bool


def _tensors(x_num, x_cat, y, device):
    return (torch.as_tensor(x_num, dtype=torch.float32, device=device),
            torch.as_tensor(x_cat, dtype=torch.long, device=device),
            torch.as_tensor(np.array(y, dtype=np.float32), device=device))


def fit(dados_tr, dados_va, cardinalidades, config: STabConfig = BASELINE, seed: int = cfg.SEED,
        device: str = "cpu", verbose: bool = False, registrar_ks: bool = True) -> FitResult:
    """Treina com mini-lotes e parada antecipada na perda de validação. Devolve a rede da MELHOR época."""
    set_seed(seed)
    xn, xc, yt = _tensors(*dados_tr, device)
    vn, vc, yv = _tensors(*dados_va, device)
    y_va_np = np.asarray(dados_va[2]).ravel()
    model = STab(xn.shape[1], cardinalidades, config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = _loss_fn(config.perda)
    gen = torch.Generator().manual_seed(seed)

    n = len(xn)
    best, best_epoch, best_state, ruins, rows, parou_cedo = float("inf"), 0, None, 0, [], False
    for epoca in range(1, config.max_epocas + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        soma = torch.zeros((), device=device)
        for i in range(0, n, config.batch_size):
            idx = perm[i:i + config.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xn[idx], xc[idx]), yt[idx])
            loss.backward()
            opt.step()
            soma += loss.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            logit_v = model(vn, vc)
            val_loss = float(loss_fn(logit_v, yv))
            p_v = torch.sigmoid(logit_v).cpu().numpy()
        if not np.isfinite(val_loss) or not np.isfinite(p_v).all():
            break
        rows.append({"epoca": epoca, "treino_loss": float(soma) / n, "val_loss": val_loss,
                     "val_ks": ks_score(y_va_np, p_v) if registrar_ks else float("nan")})
        if verbose and epoca % 10 == 0:
            print(f"época {epoca:4d} | treino {rows[-1]['treino_loss']:.4f} | val {val_loss:.4f} | KS val {rows[-1]['val_ks']:.4f}")
        if val_loss < best - config.min_delta:
            best, best_epoch, ruins = val_loss, epoca, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            ruins += 1
            if ruins >= config.paciencia:
                parou_cedo = True
                break
    if best_state is None:
        raise FloatingPointError("o treino divergiu antes de qualquer época válida")
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(model, pd.DataFrame(rows), best_epoch, best, len(rows), parou_cedo)


def predict_proba(model: nn.Module, x_num, x_cat, device: str = "cpu", lote: int = 4096) -> np.ndarray:
    """Probabilidade de churn (vetor 1-D em [0, 1]), pronta para `src.metrics`."""
    model.eval()
    xn = torch.as_tensor(x_num, dtype=torch.float32, device=device)
    xc = torch.as_tensor(x_cat, dtype=torch.long, device=device)
    saida = []
    with torch.no_grad():
        for i in range(0, len(xn), lote):
            saida.append(torch.sigmoid(model(xn[i:i + lote], xc[i:i + lote])).cpu().numpy())
    return np.concatenate(saida).astype(float)


# Avaliação
def avaliar_configuracao(config: STabConfig, fold: int, seeds=(cfg.SEED,), etapa: str = "E0_baseline",
                         obs: str = "", incluir_teste: bool = True, device: str = "cpu"):
    """Treina a configuração em cada semente e devolve (DataFrame de resultados, saídas por semente).

    O DataFrame segue o formato de `src.metrics` (uma linha por semente e conjunto). O teste só é
    carregado com `incluir_teste=True` (registro da escada; NUNCA para escolher).
    """
    data = load_xy(fold, cfg.SET_NAMES if incluir_teste else ("treino", "validacao"))
    card = data.pop("_cardinalidades")
    frames, saidas = [], {}
    for s in seeds:
        r = fit(data["treino"], data["validacao"], card, config, seed=s, device=device)
        scores = {c: (y, predict_proba(r.model, xn, xc, device)) for c, (xn, xc, y) in data.items()}
        hp = {**config_to_dict(config), "melhor_epoca": r.best_epoch, "epocas_rodadas": r.n_epocas,
              "parou_cedo": r.parou_cedo}
        frames.append(evaluate_sets(MODELO, VARIANTE, fold, scores, hiperparametros=hp, obs=obs,
                                    etapa=etapa, semente=s))
        saidas[s] = {"fit": r, "scores": scores}
    return pd.concat(frames, ignore_index=True), saidas


# Busca de hiperparâmetros com Optuna
def suggest_config(trial) -> STabConfig:
    """Espaço de busca: d_model, cabeças, profundidade, dropout, expansão do H, pooling do gate, perda,
    taxa de aprendizagem, regularização e tamanho do lote."""
    d_model = trial.suggest_categorical("d_model", [8, 16, 32])
    n_heads = trial.suggest_categorical("n_heads", [2, 4])
    return STabConfig(
        d_model=d_model, n_heads=n_heads,
        profundidade=trial.suggest_int("profundidade", 1, 2),
        dropout=round(trial.suggest_float("dropout", 0.0, 0.3, step=0.1), 1),
        ffn_mult=trial.suggest_categorical("ffn_mult", [2, 4]),
        pooling=trial.suggest_categorical("pooling", list(POOLINGS)),
        perda=trial.suggest_categorical("perda", list(LOSSES)),
        lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
    )


def make_objective(fold: int = 1, seed: int = cfg.SEED, device: str = "cpu"):
    """Função objetivo do Optuna: maximiza o KS de VALIDAÇÃO. Só treino e validação são lidos."""
    import optuna

    data = load_xy(fold)
    card = data.pop("_cardinalidades")
    y_va = data["validacao"][2]

    def objective(trial):
        c = suggest_config(trial)
        try:
            r = fit(data["treino"], data["validacao"], card, c, seed=seed, device=device, registrar_ks=False)
        except FloatingPointError:
            raise optuna.TrialPruned("treino divergiu")
        p = predict_proba(r.model, data["validacao"][0], data["validacao"][1], device)
        trial.set_user_attr("val_auroc", float(roc_auc_score(y_va, p)))
        trial.set_user_attr("melhor_epoca", r.best_epoch)
        trial.set_user_attr("config", config_to_dict(c))
        return ks_score(y_va, p)

    return objective


def run_study(n_trials: int = 100, fold: int = 1, seed: int = cfg.SEED, device: str = "cpu",
              storage_dir: Path = OPTUNA_DIR, mostrar_progresso: bool = True, timeout: float | None = None):
    """Cria (ou RETOMA) o estudo e roda até `n_trials` tentativas no total, ou até `timeout` segundos.

    O estudo fica em SQLite em `storage_dir` (no Colab, aponte para o Drive para sobreviver à sessão).
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    nome = f"stab_{VARIANTE}_fold{fold}"
    storage = f"sqlite:///{(storage_dir / (nome + '.db')).as_posix()}"
    try:
        feitas = len(optuna.load_study(study_name=nome, storage=storage).trials)
    except KeyError:
        feitas = 0
    study = optuna.create_study(study_name=nome, storage=storage, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed + feitas))
    faltam = n_trials - len(study.trials)
    if faltam > 0:
        study.optimize(make_objective(fold, seed, device), n_trials=faltam, timeout=timeout,
                       show_progress_bar=mostrar_progresso)
    return study


def trials_table(study) -> pd.DataFrame:
    """Tentativas concluídas (KS e AUROC de validação, época, configuração), da melhor para a pior."""
    rows = [{"trial": t.number, "val_ks": t.value, "val_auroc": t.user_attrs["val_auroc"],
             "melhor_epoca": t.user_attrs["melhor_epoca"], **t.user_attrs["config"]}
            for t in study.trials if t.state.name == "COMPLETE"]
    return pd.DataFrame(rows).sort_values(["val_ks", "val_auroc"], ascending=False).reset_index(drop=True)


def reavaliar_candidatas(study, k: int = 5, seeds=(42, 43, 44), fold: int = 1, device: str = "cpu"):
    """Reavalia as k melhores tentativas com várias sementes (só validação) e escolhe a de maior KS médio."""
    top = trials_table(study).head(k)
    data = load_xy(fold)
    card = data.pop("_cardinalidades")
    xn_v, xc_v, y_va = data["validacao"]
    linhas, configs = [], {}
    for _, row in top.iterrows():
        c = config_from_dict(row.to_dict())
        ks, auc = [], []
        for s in seeds:
            try:
                r = fit(data["treino"], data["validacao"], card, c, seed=s, device=device, registrar_ks=False)
            except FloatingPointError:
                continue
            p = predict_proba(r.model, xn_v, xc_v, device)
            ks.append(ks_score(y_va, p))
            auc.append(roc_auc_score(y_va, p))
        if not ks:
            continue
        linhas.append({"trial": int(row["trial"]), "ks_trial_original": row["val_ks"],
                       "val_ks_media": float(np.mean(ks)),
                       "val_ks_dp": float(np.std(ks, ddof=1)) if len(ks) > 1 else 0.0,
                       "val_auroc_media": float(np.mean(auc)), "sementes": len(ks)})
        configs[int(row["trial"])] = c
    if not linhas:
        raise RuntimeError("nenhuma candidata treinou com sucesso")
    tab = pd.DataFrame(linhas).sort_values(["val_ks_media", "val_auroc_media"], ascending=False).reset_index(drop=True)
    return tab, configs[int(tab.loc[0, "trial"])]


def export_trials(study, fold: int = 1, out_dir: Path = cfg.REPORTS_TABLES) -> Path:
    """Salva as tentativas em CSV (versionado), já que o banco do Optuna fica fora do Git."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"optuna_stab_{VARIANTE}_fold{fold}_trials.csv"
    trials_table(study).to_csv(path, index=False)
    return path


def etapa_busca(etapa: str, n_trials: int = 100, fold: int = 1, k: int = 5, seeds_rerank=(42, 43, 44),
                seeds_registro=(42, 43, 44), device: str = "cpu", timeout: float | None = None,
                storage_dir: Path = OPTUNA_DIR, out_dir: Path = cfg.REPORTS_TABLES,
                mostrar_progresso: bool = True) -> dict:
    """Uma etapa de busca completa, usando SÓ treino e validação para escolher:

    1. Optuna maximizando o KS de validação (até `n_trials` ou `timeout` segundos; retoma se interrompido);
    2. reavalia as `k` melhores com várias sementes e escolhe a de maior KS médio (desempate AUROC);
    3. salva a configuração (`stab_melhor.json`) e todas as tentativas (CSV);
    4. registra a configuração escolhida na `etapa` (o teste entra só no registro).
    """
    from .metrics import save_results

    out_dir = Path(out_dir)
    study = run_study(n_trials, fold, device=device, storage_dir=storage_dir,
                      mostrar_progresso=mostrar_progresso, timeout=timeout)
    export_trials(study, fold, out_dir)
    ranking, melhor = reavaliar_candidatas(study, k, seeds_rerank, fold, device)
    save_config(melhor, out_dir / "stab_melhor.json")
    obs = f"melhor de {len(study.trials)} tentativas Optuna; escolha por KS de validação"
    res, saidas = avaliar_configuracao(melhor, fold, seeds_registro, etapa=etapa, obs=obs, device=device)
    save_results(res, out_dir)
    return {"study": study, "ranking": ranking, "config": melhor, "resultados": res, "saidas": saidas}


def melhor_etapa(results: pd.DataFrame, etapas, fold: int = 1):
    """Entre as `etapas`, a de maior KS MÉDIO de VALIDAÇÃO no fold (desempate: AUROC). Nunca olha o teste."""
    return _melhor_etapa_mlp(results, etapas, fold=fold, modelo=MODELO)


def etapa_final(config: STabConfig, etapa: str = "E3_final_4folds", folds=tuple(range(1, cfg.K_FOLDS + 1)),
                seeds=(42, 43, 44), device: str = "cpu", out_dir: Path = cfg.REPORTS_TABLES,
                salvar_pred: bool = True, bag: bool = True):
    """Retreina a configuração escolhida em cada fold e semente e registra tudo."""
    from .metrics import save_results

    frames, saidas = [], {}
    for f in folds:
        res, s = avaliar_configuracao(config, f, seeds, etapa=etapa,
                                      obs="configuração escolhida no Fold 1, retreinada neste fold", device=device)
        frames.append(res)
        saidas[f] = s
    df = pd.concat(frames, ignore_index=True)
    save_results(df, out_dir)
    if salvar_pred or bag:
        from . import predicoes
        if salvar_pred:   # probabilidades de validação/teste -> reports/predictions/ (ensembles, KS fora da amostra, IC)
            for f, s in saidas.items():
                predicoes.salvar_predicoes(MODELO, etapa, VARIANTE, f, s)
        if bag:           # média das sementes como etapa própria: <etapa>_bag
            predicoes.registrar_bag(MODELO, VARIANTE, etapa, saidas, out_dir)
    return df, saidas


def gates_medios(model: STab, x_num, x_cat, nomes_colunas=None, device: str = "cpu") -> pd.DataFrame:
    """Gate médio (sobre o conjunto e os canais) por coluna e bloco: quanto o modulador deixa passar de H(x_i).

    Útil para a interpretação nos slides. Valores perto de 0 = coluna "silenciada"; perto de 1 = "liberada".
    """
    nomes = nomes_colunas or (cfg.NUMERIC_COLS + cfg.CATEGORICAL_COLS)
    model.eval()
    model.registrar_gates(True)
    xn = torch.as_tensor(x_num, dtype=torch.float32, device=device)
    xc = torch.as_tensor(x_cat, dtype=torch.long, device=device)
    somas = None
    with torch.no_grad():
        for i in range(0, len(xn), 4096):
            model(xn[i:i + 4096], xc[i:i + 4096])
            g = [b.ultimo_gate.mean(dim=-1).sum(dim=0).cpu().numpy() for b in model.blocos if b.usa_gate]
            somas = g if somas is None else [a + b for a, b in zip(somas, g)]
    model.registrar_gates(False)
    if somas is None:
        raise ValueError("o modelo não tem gate (config.gate=False)")
    return pd.DataFrame({f"bloco_{j + 1}": s / len(xn) for j, s in enumerate(somas)}, index=nomes)
