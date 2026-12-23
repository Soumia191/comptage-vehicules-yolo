"""Conditions difficiles : simulation (pour l'entraînement et le banc d'essai) et amélioration d'image.

Conditions simulées sur une image BGR (uint8), avec une sévérité entre 0 (aucun effet) et 1 :

    nuit            assombrissement, bruit du capteur, halos des sources lumineuses, phares (si boîtes connues)
    pluie           ciel couvert, stries de pluie (renouvelées à chaque image), gouttes sur l'objectif
    brouillard      diffusion atmosphérique, plus forte au loin (haut de l'image)
    poussiere       comme le brouillard, teinte ocre (chergui, vent de sable)
    eblouissement   soleil rasant dans le champ : halo, perte de contraste, reflets
    flou            flou de bougé (vibration du mât, vitesse)
    basse_qualite   caméra bas de gamme : basse résolution, compression JPEG forte, bruit

Pour une vidéo, ``ConditionSimulator`` garde les paramètres fixes d'une image à l'autre (position du
soleil, gouttes sur l'objectif, angle de la pluie) et ne renouvelle que ce qui doit bouger (stries).

Ces simulations ne remplacent pas de vraies vidéos de nuit ou de pluie : elles servent à augmenter le
jeu d'entraînement et à mesurer la PERTE de performance de façon contrôlée, sur la même vérité terrain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

CONDITIONS = ("nuit", "pluie", "brouillard", "poussiere", "eblouissement", "flou", "basse_qualite")
# tirage pour l'augmentation : la nuit et la pluie sont les cas les plus fréquents au Maroc
DEFAULT_WEIGHTS = {"nuit": 0.30, "pluie": 0.20, "brouillard": 0.12, "poussiere": 0.10,
                   "eblouissement": 0.10, "flou": 0.10, "basse_qualite": 0.08}


def _f(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def _u8(f: np.ndarray) -> np.ndarray:
    return np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _glow(canvas: np.ndarray, cx: float, cy: float, radius: float, color: tuple, strength: float) -> None:
    """Ajoute un halo gaussien (en place) sur une image float32."""
    H, W = canvas.shape[:2]
    r = max(2.0, radius)
    x0, x1 = int(max(0, cx - 3 * r)), int(min(W, cx + 3 * r + 1))
    y0, y1 = int(max(0, cy - 3 * r)), int(min(H, cy + 3 * r + 1))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)) * strength
    canvas[y0:y1, x0:x1] += g[..., None] * np.asarray(color, np.float32)


@dataclass
class ConditionSimulator:
    """Applique une condition avec des paramètres stables d'une image à l'autre (vidéo)."""

    condition: str
    severity: float = 0.6
    seed: int = 0
    _static: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.condition not in CONDITIONS:
            raise ValueError(f"Condition inconnue : {self.condition} (attendu : {', '.join(CONDITIONS)})")
        self.severity = float(np.clip(self.severity, 0.0, 1.0))
        self.rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------------ API
    def __call__(self, img: np.ndarray, boxes: list | None = None) -> np.ndarray:
        """``boxes`` : boîtes YOLO normalisées (classe, xc, yc, w, h), utilisées pour les phares la nuit."""
        if self.severity <= 0:
            return img.copy()
        fn = getattr(self, f"_{self.condition}")
        return fn(img, boxes)

    # ------------------------------------------------------------------ conditions
    def _nuit(self, img, boxes):
        s, H, W = self.severity, img.shape[0], img.shape[1]
        f = _f(img)
        lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # sources lumineuses = petites zones bien plus claires que leur voisinage (phares, feux, lampadaires),
        # pas le ciel qui est clair mais étendu
        local = cv2.GaussianBlur(lum, (0, 0), max(H, W) / 40)
        bright = np.clip((lum - local - 0.12) / 0.15, 0, 1) * np.clip((lum - 0.6) / 0.2, 0, 1)
        dark = np.power(f, 1.0 + 2.2 * s) * (1.0 - 0.85 * s)              # assombrissement non linéaire
        sky = np.clip((local - 0.5) / 0.3, 0, 1)                           # grandes zones claires (ciel) : éteintes
        dark *= (1.0 - 0.6 * s * sky)[..., None]
        dark *= np.array([1.08, 0.97, 0.88], np.float32) ** s             # dominante froide (capteur de nuit)
        bloom = cv2.GaussianBlur(bright, (0, 0), 2 + 6 * s)[..., None] * f
        out = dark * (1 - bright[..., None]) + f * bright[..., None] * 0.9 + bloom * 0.8 * s
        if boxes:
            if "lights" not in self._static:
                self._static["lights"] = self.rng.random(4096)
            draws = self._static["lights"]
            for i, (_, xc, yc, w, h) in enumerate(boxes):
                bw, bh = w * W, h * H
                if bw < 6 or bh < 6:
                    continue
                front = draws[i % len(draws)] < 0.6                      # phares (blanc) ou feux arrière (rouge)
                color = (0.75, 0.92, 1.0) if front else (0.15, 0.15, 1.0)
                y = (yc + 0.25 * h) * H
                for x in ((xc - 0.3 * w) * W, (xc + 0.3 * w) * W):
                    _glow(out, x, y, 0.08 * bw + 1, color, 0.9 * s)
        noise = self.rng.normal(0, 0.012 + 0.05 * s, out.shape).astype(np.float32)
        noise[..., 1:] += self.rng.normal(0, 0.01 * s, (H, W, 2)).astype(np.float32)   # bruit de chrominance
        return _u8(out + noise)

    def _pluie(self, img, boxes):
        s, H, W = self.severity, img.shape[0], img.shape[1]
        f = _f(img)
        mean = f.mean(axis=(0, 1), keepdims=True)
        f = (f * (1 - 0.35 * s) + mean * 0.35 * s) * (1 - 0.2 * s)      # ciel couvert : contraste et lumière en baisse
        f = cv2.GaussianBlur(f, (0, 0), 0.4 + 0.8 * s)
        if "angle" not in self._static:
            self._static["angle"] = float(self.rng.uniform(-20, 20))
            n_drops = int(6 + 20 * s)
            self._static["drops"] = [(self.rng.uniform(0, W), self.rng.uniform(0, H),
                                      self.rng.uniform(0.02, 0.06) * W) for _ in range(n_drops)]
        streaks = np.zeros((H, W), np.float32)
        n = int(W * H / 900 * s)
        L = max(6, int(0.03 * H * (0.5 + s)))
        a = np.deg2rad(self._static["angle"])
        dx, dy = L * np.sin(a), L * np.cos(a)
        xs, ys = self.rng.uniform(0, W, n), self.rng.uniform(-L, H, n)
        inten = self.rng.uniform(0.35, 0.9, n)
        for x, y, v in zip(xs, ys, inten):
            cv2.line(streaks, (int(x), int(y)), (int(x + dx), int(y + dy)), float(v), 1, cv2.LINE_AA)
        streaks = cv2.GaussianBlur(streaks, (0, 0), 0.7)
        f = f + streaks[..., None] * 0.55 * s * np.array([0.95, 0.95, 0.9], np.float32)
        for x, y, r in self._static["drops"]:                              # gouttes sur l'objectif : zones floues
            x0, x1, y0, y1 = int(max(0, x - r)), int(min(W, x + r)), int(max(0, y - r)), int(min(H, y + r))
            if x1 - x0 > 4 and y1 - y0 > 4:
                patch = f[y0:y1, x0:x1]
                yy, xx = np.mgrid[y0:y1, x0:x1]
                m = (((xx - x) ** 2 + (yy - y) ** 2) <= r * r)[..., None]
                f[y0:y1, x0:x1] = np.where(m, cv2.GaussianBlur(patch, (0, 0), 3 + 5 * s) * 1.05, patch)
        return _u8(f)

    def _brouillard(self, img, boxes, airlight=(0.82, 0.83, 0.84), base=0.0):
        s, H, W = self.severity, img.shape[0], img.shape[1]
        f = _f(img)
        depth = base + (1 - base) * (1 - np.linspace(0, 1, H, dtype=np.float32))  # haut de l'image = loin
        depth = (0.25 + depth)[:, None, None]
        t = np.exp(-(0.3 + 2.2 * s) * depth)                                       # transmission
        A = np.asarray(airlight, np.float32)
        out = f * t + A * (1 - t)
        return _u8(cv2.GaussianBlur(out, (0, 0), 0.3 + 1.2 * s))

    def _poussiere(self, img, boxes):
        # vent de sable / chergui : lumière diffuse ocre, répartie plus uniformément que le brouillard
        return self._brouillard(img, boxes, airlight=(0.45, 0.64, 0.80), base=0.3)

    def _eblouissement(self, img, boxes):
        s, H, W = self.severity, img.shape[0], img.shape[1]
        if "sun" not in self._static:
            self._static["sun"] = (float(self.rng.uniform(0.15, 0.85) * W), float(self.rng.uniform(0.0, 0.25) * H))
        cx, cy = self._static["sun"]
        f = _f(img)
        mean = f.mean()
        f = f * (1 - 0.45 * s) + mean * 0.45 * s                              # voile : contraste en baisse
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        sigma = (0.15 + 0.35 * s) * max(H, W)
        f += (np.exp(-r2 / (2 * sigma ** 2)) * (0.9 * s))[..., None] * np.array([0.85, 0.95, 1.0], np.float32)
        ccx, ccy = W / 2, H / 2                                                # reflets le long de l'axe soleil-centre
        for k, rad in ((0.6, 0.05), (1.1, 0.03), (1.5, 0.08)):
            _glow(f, cx + (ccx - cx) * k * 2, cy + (ccy - cy) * k * 2, rad * W, (0.6, 0.8, 1.0), 0.25 * s)
        return _u8(f)

    def _flou(self, img, boxes):
        s = self.severity
        if "kernel" not in self._static:
            k = int(5 + 30 * s) | 1
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1.0
            ang = float(self.rng.uniform(-30, 30))
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0)
            kernel = cv2.warpAffine(kernel, M, (k, k))
            self._static["kernel"] = kernel / max(kernel.sum(), 1e-6)
        return cv2.filter2D(img, -1, self._static["kernel"])

    def _basse_qualite(self, img, boxes):
        s, H, W = self.severity, img.shape[0], img.shape[1]
        k = 1 + 3 * s
        small = cv2.resize(img, (max(16, int(W / k)), max(16, int(H / k))), interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        q = int(45 - 37 * s)
        ok, enc = cv2.imencode(".jpg", up, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else up
        noise = self.rng.normal(0, 4 + 8 * s, out.shape)
        return np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def random_condition(rng: np.random.Generator, weights: dict | None = None,
                     severity_range: tuple[float, float] = (0.35, 0.9)) -> tuple[str, float]:
    w = weights or DEFAULT_WEIGHTS
    names = [c for c in CONDITIONS if w.get(c, 0) > 0]
    p = np.array([w[c] for c in names], float)
    return str(rng.choice(names, p=p / p.sum())), float(rng.uniform(*severity_range))


# ---------------------------------------------------------------------------- amélioration à l'inférence


def mean_luminance(img: np.ndarray) -> float:
    """Luminance moyenne (0-255), calculée sur une vignette pour aller vite."""
    small = cv2.resize(img, (160, max(1, int(160 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


class LowLightEnhancer:
    """Éclaircit les images sombres AVANT la détection (l'image affichée et la lecture du feu restent
    l'originale). Mode ``auto`` : actif quand la luminance moyenne lissée passe sous ``dark_threshold``
    (avec hystérésis pour éviter de basculer à chaque image) ; ``always`` ; ``off``.

    Méthode : léger débruitage (filtre bilatéral), correction gamma vers ``target_mean`` puis CLAHE sur la
    luminance (contraste local), ce qui fait ressortir les silhouettes sans saturer les phares.
    """

    def __init__(self, mode: str = "off", dark_threshold: float = 70.0, target_mean: float = 105.0,
                 clip_limit: float = 2.0, tile: int = 8, smoothing: float = 0.1):
        if mode not in ("off", "auto", "always"):
            raise ValueError("enhancement.mode : off | auto | always")
        self.mode, self.dark_threshold, self.target_mean = mode, dark_threshold, target_mean
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
        self.smoothing = smoothing
        self._lum: float | None = None
        self.active = False
        self.frames_enhanced = 0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.mode == "off":
            return img
        lum = mean_luminance(img)
        self._lum = lum if self._lum is None else (1 - self.smoothing) * self._lum + self.smoothing * lum
        if self.mode == "auto":
            if self.active and self._lum > self.dark_threshold * 1.15:
                self.active = False
            elif not self.active and self._lum < self.dark_threshold:
                self.active = True
            if not self.active:
                return img
        self.frames_enhanced += 1
        return self.enhance(img, self._lum)

    def enhance(self, img: np.ndarray, lum: float | None = None) -> np.ndarray:
        lum = mean_luminance(img) if lum is None else lum
        gamma = float(np.clip(np.log(self.target_mean / 255.0) / np.log(max(lum, 1.0) / 255.0), 0.3, 1.0))
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        # léger débruitage avant d'éclaircir : sinon le bruit du capteur de nuit est amplifié
        g = cv2.LUT(cv2.bilateralFilter(img, 5, 25, 5), lut)
        lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
        lab[..., 0] = self.clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
