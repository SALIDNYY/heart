from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame

# ---------- мобильные настройки ----------
FULLSCREEN = True
TARGET_FPS = 24
MAX_WIDTH = 540             # внутренний рендер 540p — хватает для телефона
HEART_WIDTH = 0.98
CENTER_Y = 0.46

TURN = 142.16
BACKGROUND = (0, 0, 0)
SEED = 14

AMBIENT_STARS = 30
GLITTER_STARS = 90
GLITTER_SHARPNESS = 10

THICKNESS = 0.24
SOFTNESS = 0.16
EDGE_SOFT = 0.26
EDGE_DIM = 0.75
CAMERA_DISTANCE = 4.5
DEPTH_DIM = 0.8
BACK_DIM = 0.06
BACK_FADE = (-0.35, 0.2)
MIN_SQUASH = 0.55
TOP_LIGHT = 0.0
KEY_LIGHT = (-0.45, 0.55, 0.70)

PHRASE_SIZE = 30
LINE_SPACING = 0.72
PHRASE_GAP = -0.18
ROW_MARGIN = -0.02
TEXT_LAYERS = 2
LAYER_SINK = 0.05
LAYER_LIGHT = 0.42
RIM_SPACING = 0.075
RIM_INSET = 0.02
RIM_SIZE = 0.8
RIM_LIGHT = 0.9

PHRASES = (
    ("Я тебя люблю", "latin"),
    ("Te amo", "latin"),
    ("Je t'aime", "latin"),
    ("Ti amo", "latin"),
    ("Ich liebe dich", "latin"),
    ("Eu te amo", "latin"),
    ("Amo te", "latin"),
    ("Σ' αγαπώ", "latin"),
    ("Я тебя люблю", "latin"),
    ("愛してる", "japanese"),
    ("사랑해요", "korean"),
    ("我爱你", "chinese"),
    ("أحبك", "latin"),
    ("אני אוהב אותך", "latin"),
    ("मैं तुमसे प्यार करता हूँ", "devanagari"),
    ("ฉันรักคุณ", "thai"),
    ("Ik hou van jou", "latin"),
    ("Jag älskar dig", "latin"),
    ("Kocham cię", "latin"),
    ("Səni sevirəm", "latin"),
    ("Nakupenda", "latin"),
    ("Rakastan sinua", "latin"),
    ("Te iubesc", "latin"),
    ("Szeretlek", "latin"),
    ("Ég elska þig", "latin"),
    ("Is breá liom thú", "latin"),
    ("Я тебе кохаю", "latin"),
    ("Anh yêu em", "latin"),
)

FONTS = {
    "latin": ("segoeui.ttf", "segoeui,arial,dejavusans,helvetica"),
    "japanese": ("YuGothM.ttc", "yugothicmedium,meiryo,msgothic,notosanscjkjp,hiraginosans"),
    "korean": ("malgun.ttf", "malgungothic,applegothic,notosanscjkkr"),
    "chinese": ("msyh.ttc", "microsoftyahei,simhei,notosanscjksc,pingfangsc"),
    "devanagari": ("Nirmala.ttf", "nirmalaui,mangal,notosansdevanagari,kohinoordevanagari"),
    "thai": ("leelawui.ttf", "leelawadeeui,tahoma,notosansthai,thonburi"),
}
SHAPING = {"devanagari": "Deva", "thai": "Thai", "japanese": "Jpan", "korean": "Kore", "chinese": "Hans"}

SPARKLE_SIZE = 84
SPARKLE_BRIGHTNESS = 1.7
SPARKLE_RAY = 0.085
SPARKLE_LEVELS = 6

PALETTE = ((0.00, (0, 0, 0)), (1.00, (255, 170, 225)))
NEON_GLOW = (255, 120, 200)
STAR_COLOR = (255, 236, 248)
COLOR_JITTER = 0.0
BRIGHTNESS = 1.25
GLOW = 0.8
GLOW_WIDE = 0.35

USERNAME = "diamondart.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
HUD_FONT = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"

TAU = math.tau
MIN_FONT_PX = 6
SIZE_STEP = 1.06
SQUASH_LEVELS = 8
COLOR_LEVELS = 48
CACHE_LIMIT = 20000


# ---------- математика ----------
def smoothstep(lo, hi, x):
    x = np.clip((np.asarray(x, dtype=np.float32) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def palette_color(light: float) -> tuple[int, int, int]:
    stops = [s for s, _ in PALETTE]
    colors = np.array([c for _, c in PALETTE], np.float32)
    rgb = [np.interp(light, stops, colors[:, k]) for k in range(3)]
    return tuple(int(round(v)) for v in rgb)


def heart_outline(samples: int = 1800) -> np.ndarray:
    t = np.linspace(0, TAU, samples, endpoint=False)
    x = np.sin(t) ** 3
    y = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 16
    step = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    length = np.concatenate([[0.0], np.cumsum(step)])
    even = np.linspace(0, length[-1], samples, endpoint=False)
    x = np.interp(even, length, np.append(x, x[0]))
    y = np.interp(even, length, np.append(y, y[0]))
    width = SOFTNESS / length[-1] * samples
    blur = np.exp(-0.5 * (np.fft.fftfreq(samples) * TAU / samples * width) ** 2)
    x = np.real(np.fft.ifft(np.fft.fft(x) * blur))
    y = np.real(np.fft.ifft(np.fft.fft(y) * blur))
    scale = 1.0 / np.abs(x).max()
    y = (y - 0.5 * (y.max() + y.min())) * scale
    return np.stack([x * scale, y], axis=1).astype(np.float32)


def row_segments(outline: np.ndarray, y: float, margin: float) -> list[tuple[float, float]]:
    a, b = outline, np.roll(outline, -1, axis=0)
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0
    share = (y - a[cross, 1]) / (b[cross, 1] - a[cross, 1])
    xs = np.sort(a[cross, 0] + share * (b[cross, 0] - a[cross, 0]))
    pairs = [(xs[k] + margin, xs[k + 1] - margin) for k in range(0, len(xs) - 1, 2)]
    return [(lo, hi) for lo, hi in pairs if hi > lo]


def edge_distance(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = np.stack([np.ravel(x), np.ravel(y)], axis=1).astype(np.float32)
    # шаг 12 — достаточно для soft-границы, в 3 раза быстрее
    sub = outline[::12]
    return np.min(
        np.linalg.norm(points[:, None, :] - sub[None, :, :], axis=2), axis=1
    ).reshape(np.shape(x))


def heart_depth(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return THICKNESS * np.sqrt(np.clip(edge_distance(outline, x, y) / 0.55, 0.0, 1.0))


def surface_normal(outline: np.ndarray, x: np.ndarray, y: np.ndarray, side: float) -> np.ndarray:
    step = 0.02
    dx = (heart_depth(outline, x + step, y) - heart_depth(outline, x - step, y)) / (2 * step)
    dy = (heart_depth(outline, x, y + step) - heart_depth(outline, x, y - step)) / (2 * step)
    normal = np.stack([-side * dx, -side * dy, np.full_like(dx, side)], axis=1)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


# ---------- Layout / Heart / Stars ----------
class Layout:
    def __init__(self, widths: np.ndarray, rng):
        self.widths = widths
        self.rng = rng
        self.items: list[tuple[float, float, int, float]] = []

    def pick(self, room: float, size: float, previous: int) -> int:
        fits = np.flatnonzero((self.widths * size <= room) & (np.arange(len(self.widths)) != previous))
        if len(fits) == 0:
            return -1
        return int(self.rng.choice(fits))

    def fill(self, lo: float, hi: float, y: float, size: float, swell: float) -> None:
        room_size = size * swell
        gap = PHRASE_GAP * room_size
        chosen, used, previous = [], 0.0, -1
        while True:
            phrase = self.pick(hi - lo - used - gap * (len(chosen) + 1), room_size, previous)
            if phrase < 0:
                break
            chosen.append(phrase)
            used += self.widths[phrase] * room_size
            previous = phrase
        if not chosen:
            return
        spare = (hi - lo - used) / (len(chosen) + 1)
        x = lo + spare
        for phrase in chosen:
            w = self.widths[phrase] * room_size
            self.items.append((x + w / 2, y, phrase, size))
            x += w + spare


def layout_rows(outline: np.ndarray, widths: np.ndarray, rng, size: float, offset: float):
    layout = Layout(widths, rng)
    top, bottom = outline[:, 1].max(), outline[:, 1].min()
    y = top - size * LINE_SPACING * (0.75 + offset)
    while y > bottom + size * LINE_SPACING * 0.5:
        swell = CAMERA_DISTANCE / (
            CAMERA_DISTANCE - float(heart_depth(outline, np.array([0.0]), np.array([y]))[0])
        )
        for lo, hi in row_segments(outline, y, ROW_MARGIN):
            layout.fill(lo, hi, y, size, swell)
        y -= size * LINE_SPACING * swell
    return layout.items


class Heart:
    def __init__(self, unit_px: float, measure):
        rng = np.random.default_rng(SEED)
        self.outline = heart_outline()
        widths = np.array([measure(text, group) for text, group in PHRASES]) / 100.0
        face = np.array(
            [
                (x, y, phrase, 0.98 - LAYER_SINK * layer, LAYER_LIGHT ** layer)
                for layer in range(TEXT_LAYERS)
                for x, y, phrase, size in layout_rows(
                    self.outline, widths, rng, PHRASE_SIZE / unit_px, layer / TEXT_LAYERS
                )
            ],
            np.float32,
        )
        rim_x, rim_y, rim_nx, rim_ny = self.rim()
        self.front = len(face)
        rims = len(rim_x)
        phrase = np.concatenate([face[:, 2], rng.integers(0, len(PHRASES), rims)]).astype(int)
        jitter = rng.uniform(-COLOR_JITTER, COLOR_JITTER, self.front + rims).astype(np.float32)
        x = np.concatenate([face[:, 0], -face[:, 0], rim_x, -rim_x]).astype(np.float32)
        y = np.concatenate([face[:, 1], face[:, 1], rim_y, rim_y]).astype(np.float32)
        count = len(x)
        self.phrase = np.concatenate([phrase[: self.front], phrase[: self.front], phrase[self.front:], phrase[self.front:]])
        on_rim = np.arange(count) >= 2 * self.front
        self.size = np.where(on_rim, RIM_SIZE, 1.0).astype(np.float32) * PHRASE_SIZE
        self.light = np.concatenate([face[:, 4], face[:, 4], np.full(2 * rims, RIM_LIGHT, np.float32)])
        top, bottom = self.outline[:, 1].max(), self.outline[:, 1].min()
        self.bias = np.concatenate([jitter[: self.front], jitter[: self.front], jitter[self.front:], jitter[self.front:]])
        self.bias = (self.bias - TOP_LIGHT * (top - y) / (top - bottom)).astype(np.float32)
        depth = heart_depth(self.outline, face[:, 0], face[:, 1]) * face[:, 3]
        self.anchor = np.stack(
            [x, y, np.concatenate([depth, -depth, np.zeros(2 * rims, np.float32)])], axis=1
        )
        self.normal = np.concatenate(
            [
                surface_normal(self.outline, face[:, 0], face[:, 1], 1.0),
                surface_normal(self.outline, -face[:, 0], face[:, 1], -1.0),
                np.stack([rim_nx, rim_ny, np.zeros(rims, np.float32)], axis=1),
                np.stack([-rim_nx, rim_ny, np.zeros(rims, np.float32)], axis=1),
            ]
        ).astype(np.float32)
        self.soft = (EDGE_DIM + (1.0 - EDGE_DIM) * smoothstep(
            0.0, EDGE_SOFT, edge_distance(self.outline, x, y)
        )).astype(np.float32)
        self.stars = Stars(self, rng)

    def rim(self):
        outline = self.outline
        tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        if np.sum(normal * outline) < 0:
            normal = -normal
        length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))])
        picks = np.searchsorted(length, np.arange(0.0, length[-1], RIM_SPACING))
        picks = picks[outline[picks, 0] > RIM_SPACING / 2]
        spot = outline[picks] - normal[picks] * RIM_INSET
        return (
            spot[:, 0].astype(np.float32),
            spot[:, 1].astype(np.float32),
            normal[picks, 0].astype(np.float32),
            normal[picks, 1].astype(np.float32),
        )


def glints(rng, count: int, sharpness: float) -> np.ndarray:
    return (np.sin(np.pi * rng.uniform(0, 1, count)) ** (2 * sharpness)).astype(np.float32)


def mirrored(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points, points * np.array([-1.0, 1.0, -1.0], np.float32)])


class Stars:
    def __init__(self, heart: Heart, rng):
        outline = heart.outline
        half = AMBIENT_STARS // 2
        pick = rng.integers(0, len(outline), half)
        spread = rng.uniform(1.06, 1.32, half).astype(np.float32)
        ambient = mirrored(
            np.stack(
                [outline[pick, 0] * spread, outline[pick, 1] * spread, rng.uniform(-0.7, 0.7, half).astype(np.float32)],
                axis=1,
            )
        )
        ambient_light = 0.8 * np.tile(glints(rng, half, 4), 2)
        half = GLITTER_STARS // 2
        chosen = rng.integers(0, heart.front, half)
        glitter = heart.anchor[chosen] + heart.normal[chosen] * 0.03
        glitter[:, 0] += rng.uniform(-0.07, 0.07, half).astype(np.float32)
        glitter_light = np.tile(glints(rng, half, GLITTER_SHARPNESS), 2)
        self.points = np.concatenate([ambient, mirrored(glitter)]).astype(np.float32)
        self.light = np.concatenate([ambient_light, glitter_light]).astype(np.float32)


def sparkle_shape(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    ray = lambda along, across: np.clip(1.0 - np.abs(along), 0.0, 1.0) ** 2.2 * np.exp(
        -(across / SPARKLE_RAY) ** 2
    )
    core = np.exp(-(x * x + y * y) / 0.012)
    return np.clip(np.maximum(ray(x, y), ray(y, x)) + core, 0.0, 1.0).astype(np.float32)


def find_font(group: str, size: int) -> pygame.font.Font:
    file, names = FONTS[group]
    candidates = [
        Path(os.environ.get("WINDIR", "/system/fonts")) / file,
        Path("/system/fonts") / file,
        Path("/data/data/org.python/files/fonts") / file,
    ]
    path = next((p for p in candidates if p.is_file()), None)
    matched = pygame.font.match_font(names) if path is None else None
    font = pygame.font.Font(str(path) if path else matched, size)
    if group in SHAPING:
        try:
            font.set_script(SHAPING[group])
        except Exception:
            pass
    return font


class Sprites:
    def __init__(self):
        self.fonts: dict[tuple[str, int], pygame.font.Font] = {}
        self.white: dict[tuple, pygame.Surface] = {}
        self.tinted: dict[tuple, pygame.Surface] = {}
        self.colors = [palette_color(k / (COLOR_LEVELS - 1)) for k in range(COLOR_LEVELS)]
        self.texts = list(PHRASES)
        self.sparkles: dict[tuple[int, int], pygame.Surface] = {}
        self._shape_cache: dict[int, np.ndarray] = {}

    def font(self, group: str, size: int) -> pygame.font.Font:
        key = (group, size)
        if key not in self.fonts:
            self.fonts[key] = find_font(group, size)
        return self.fonts[key]

    def measure(self, text: str, group: str) -> float:
        return self.font(group, 100).size(text)[0]

    def sparkle(self, size: int, light: int) -> pygame.Surface:
        key = (size, light)
        sprite = self.sparkles.get(key)
        if sprite is None:
            shape = self._shape_cache.get(size)
            if shape is None:
                shape = sparkle_shape(size)
                self._shape_cache[size] = shape
            color = np.array(STAR_COLOR, np.float32) * light / (COLOR_LEVELS - 1)
            pixels = shape[:, :, None] * color
            sprite = pygame.surfarray.make_surface(np.round(pixels).astype(np.uint8))
            self.sparkles[key] = sprite
        return sprite

    def get(self, text_id: int, size: int, squash: int, light: int) -> pygame.Surface:
        key = (text_id, size, squash, light)
        sprite = self.tinted.get(key)
        if sprite is not None:
            return sprite
        base = self.white.get((text_id, size, squash))
        if base is None:
            plain = self.white.get((text_id, size, SQUASH_LEVELS))
            if plain is None:
                text, group = self.texts[text_id]
                plain = self.font(group, size).render(text, True, (255, 255, 255))
                self.white[(text_id, size, SQUASH_LEVELS)] = plain
            if squash == SQUASH_LEVELS:
                base = plain
            else:
                fold = MIN_SQUASH + (1.0 - MIN_SQUASH) * squash / SQUASH_LEVELS
                base = pygame.transform.smoothscale(
                    plain, (max(1, round(plain.get_width() * fold)), plain.get_height())
                )
                self.white[(text_id, size, squash)] = base
        if len(self.tinted) > CACHE_LIMIT:
            self.tinted.clear()
        sprite = base.copy()
        sprite.fill((*self.colors[light], 255), special_flags=pygame.BLEND_RGBA_MULT)
        self.tinted[key] = sprite
        return sprite


# ---------- Painter с кэшем кадров ----------
class Painter:
    def __init__(self, width: int, height: int, heart: Heart, sprites: Sprites):
        self.k = width / 1080
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.hud_font = pygame.font.Font(
            pygame.font.match_font(HUD_FONT), max(11, round(HUD_SIZE * self.k))
        )
        self.sprites = sprites
        self.heart = heart
        self.unit = HEART_WIDTH * width / 2
        self.focal = self.unit * CAMERA_DISTANCE
        self.center = (width / 2, CENTER_Y * height)
        key = np.array(KEY_LIGHT, np.float32)
        self.key = key / np.linalg.norm(key)
        self.yaw = math.radians(TURN)
        # кэш последнего отрисованного кадра
        self._last_yaw = None
        self._cached_frame: pygame.Surface | None = None

    def draw(self) -> pygame.Surface:
        # если угол не изменился — возвращаем кэш (0% CPU)
        if self._last_yaw is not None and abs(self.yaw - self._last_yaw) < 1e-4:
            return self._cached_frame
        self.canvas.fill(BACKGROUND)
        words = self._draw_words()
        self._draw_sparkles()
        self._glow()
        self._draw_hud(words)
        self._last_yaw = self.yaw
        self._cached_frame = self.canvas.copy()
        return self.canvas

    def _project(self, points: np.ndarray):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x = points[:, 0] * c + points[:, 2] * s
        z = -points[:, 0] * s + points[:, 2] * c
        y = points[:, 1]
        depth = np.maximum(CAMERA_DISTANCE - z, 0.6)
        zoom = self.focal / depth
        return self.center[0] + x * zoom, self.center[1] - y * zoom, z, CAMERA_DISTANCE / depth

    def _draw_words(self) -> int:
        heart = self.heart
        sx, sy, z, zoom = self._project(heart.anchor)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        n = heart.normal
        facing = -n[:, 0] * s + n[:, 2] * c
        turned = np.stack([n[:, 0] * c + n[:, 2] * s, n[:, 1], facing], axis=1)
        front = np.clip((z + 1.0) / 2.0, 0.0, 1.0)
        shade = (DEPTH_DIM + (1.0 - DEPTH_DIM) * front ** 1.3) * (
            0.72 + 0.28 * np.maximum(turned @ self.key, 0.0)
        )
        shade *= BACK_DIM + (1.0 - BACK_DIM) * smoothstep(*BACK_FADE, facing)
        soft = 1.0 + (heart.soft - 1.0) * c * c
        value = np.clip((shade * heart.light * BRIGHTNESS + heart.bias) * soft, 0.0, 1.0)
        squash = MIN_SQUASH + (1.0 - MIN_SQUASH) * np.abs(facing)
        px = heart.size * self.k * zoom
        size_level = np.round(np.log(np.maximum(px, MIN_FONT_PX) / MIN_FONT_PX) / math.log(SIZE_STEP))
        sizes = np.round(MIN_FONT_PX * SIZE_STEP ** size_level).astype(int)
        folds = (
            np.round((squash - MIN_SQUASH) / (1.0 - MIN_SQUASH) * SQUASH_LEVELS)
            .clip(0, SQUASH_LEVELS)
            .astype(int)
        )
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        shown = np.flatnonzero(levels > 1)
        order = shown[np.argsort(z[shown])]
        blits = []
        for i in order:
            sprite = self.sprites.get(heart.phrase[i], sizes[i], folds[i], levels[i])
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2))))
        self.canvas.blits(blits, doreturn=False)
        return len(order)

    def _draw_sparkles(self) -> None:
        stars = self.heart.stars
        light = stars.light
        sx, sy, z, zoom = self._project(stars.points)
        front = np.clip((z + 1.3) / 2.6, 0.0, 1.0)
        value = np.clip(SPARKLE_BRIGHTNESS * light * (0.35 + 0.65 * front), 0, 1)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        grow = np.ceil(value * SPARKLE_LEVELS) / SPARKLE_LEVELS
        size = (
            np.round(SPARKLE_SIZE * self.k * zoom * grow / 2) * 2 + 1
        ).astype(int).clip(5, None)
        blits = []
        for i in np.flatnonzero(levels > 1):
            sprite = self.sprites.sparkle(size[i], levels[i])
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2)), None, pygame.BLEND_RGB_ADD))
        self.canvas.blits(blits, doreturn=False)

    def _glow(self) -> None:
        w, h = self.size
        for shrink, gain in ((4, GLOW), (12, GLOW * GLOW_WIDE)):
            small = pygame.transform.smoothscale(
                self.canvas, (max(1, w // shrink), max(1, h // shrink))
            )
            pixels = pygame.surfarray.array3d(small).astype(np.float32).max(axis=2, keepdims=True)
            neon = pixels * (1.3 * gain / 255.0) * np.array(NEON_GLOW, np.float32)
            pygame.surfarray.blit_array(small, np.clip(neon, 0, 255).astype(np.uint8))
            halo = pygame.transform.smoothscale(small, self.size)
            self.canvas.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_MAX)

    def _draw_hud(self, words: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = (
            (USERNAME, HUD_COLOR),
            (f"rotation {TURN:06.2f}° glow {GLOW:4.0%}", HUD_DIM),
            (f"languages {len(PHRASES)} words {words:,}", HUD_DIM),
        )
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


# ---------- мобильная инициализация и цикл ----------
def init_display() -> tuple[pygame.Surface, int, int]:
    pygame.init()
    if FULLSCREEN:
        info = pygame.display.Info()
        w, h = info.current_w, info.current_h
        pygame.display.set_mode((w, h), pygame.FULLSCREEN)
    else:
        w, h = 1080, 1920
        pygame.display.set_mode((w, h))
    scale = min(1.0, MAX_WIDTH / w)
    inner_w, inner_h = int(w * scale), int(h * scale)
    return pygame.display.get_surface(), inner_w, inner_h


def main() -> None:
    screen, inner_w, inner_h = init_display()

    sprites = Sprites()
    heart = Heart(HEART_WIDTH * inner_w / 2, sprites.measure)
    painter = Painter(inner_w, inner_h, heart, sprites)

    clock = pygame.time.Clock()
    running = True
    dragging = False
    last_x = 0.0

    frame = painter.draw()
    if frame.get_size() != screen.get_size():
        screen.blit(pygame.transform.smoothscale(frame, screen.get_size()), (0, 0))
    else:
        screen.blit(frame, (0, 0))
    pygame.display.flip()

    while running:
        clock.tick(TARGET_FPS)
        dirty = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging = True
                last_x = event.pos[0]
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx = event.pos[0] - last_x
                last_x = event.pos[0]
                painter.yaw += dx * 0.008
                dirty = True
            elif event.type == pygame.FINGERMOTION:
                dx = (event.x - last_x) * screen.get_width()
                last_x = event.x
                painter.yaw += dx * 0.008
                dirty = True
            elif event.type == pygame.FINGERDOWN:
                last_x = event.x
            elif event.type == pygame.FINGERUP:
                pass

        if not dirty:
            continue

        frame = painter.draw()
        if frame.get_size() != screen.get_size():
            screen.blit(pygame.transform.smoothscale(frame, screen.get_size()), (0, 0))
        else:
            screen.blit(frame, (0, 0))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()