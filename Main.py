from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Rectangle, Texture
from kivy.graphics.texture import Texture as KivyTexture
from kivy.uix.widget import Widget

# ---------- настройки ----------
TARGET_FPS = 24
MAX_WIDTH = 540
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


def palette_color(light: float):
    stops = [s for s, _ in PALETTE]
    colors = np.array([c for _, c in PALETTE], np.float32)
    rgb = [np.interp(light, stops, colors[:, k]) for k in range(3)]
    return tuple(int(round(v)) for v in rgb)


def heart_outline(samples: int = 1800):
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


def row_segments(outline, y, margin):
    a, b = outline, np.roll(outline, -1, axis=0)
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0
    share = (y - a[cross, 1]) / (b[cross, 1] - a[cross, 1])
    xs = np.sort(a[cross, 0] + share * (b[cross, 0] - a[cross, 0]))
    pairs = [(xs[k] + margin, xs[k + 1] - margin) for k in range(0, len(xs) - 1, 2)]
    return [(lo, hi) for lo, hi in pairs if hi > lo]


def edge_distance(outline, x, y):
    points = np.stack([np.ravel(x), np.ravel(y)], axis=1).astype(np.float32)
    sub = outline[::12]
    return np.min(
        np.linalg.norm(points[:, None, :] - sub[None, :, :], axis=2), axis=1
    ).reshape(np.shape(x))


def heart_depth(outline, x, y):
    return THICKNESS * np.sqrt(np.clip(edge_distance(outline, x, y) / 0.55, 0.0, 1.0))


def surface_normal(outline, x, y, side):
    step = 0.02
    dx = (heart_depth(outline, x + step, y) - heart_depth(outline, x - step, y)) / (2 * step)
    dy = (heart_depth(outline, x, y + step) - heart_depth(outline, x, y - step)) / (2 * step)
    normal = np.stack([-side * dx, -side * dy, np.full_like(dx, side)], axis=1)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


# ---------- Layout / Heart / Stars ----------
class Layout:
    def __init__(self, widths, rng):
        self.widths = widths
        self.rng = rng
        self.items = []

    def pick(self, room, size, previous):
        fits = np.flatnonzero((self.widths * size <= room) & (np.arange(len(self.widths)) != previous))
        if len(fits) == 0:
            return -1
        return int(self.rng.choice(fits))

    def fill(self, lo, hi, y, size, swell):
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


def layout_rows(outline, widths, rng, size, offset):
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
    def __init__(self, unit_px, measure):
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


def glints(rng, count, sharpness):
    return (np.sin(np.pi * rng.uniform(0, 1, count)) ** (2 * sharpness)).astype(np.float32)


def mirrored(points):
    return np.concatenate([points, points * np.array([-1.0, 1.0, -1.0], np.float32)])


class Stars:
    def __init__(self, heart, rng):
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


def sparkle_shape(size):
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    ray = lambda along, across: np.clip(1.0 - np.abs(along), 0.0, 1.0) ** 2.2 * np.exp(
        -(across / SPARKLE_RAY) ** 2
    )
    core = np.exp(-(x * x + y * y) / 0.012)
    return np.clip(np.maximum(ray(x, y), ray(y, x)) + core, 0.0, 1.0).astype(np.float32)


# ---------- Kivy-рендер ----------
class HeartCanvas(Widget):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.yaw = math.radians(TURN)
        self._last_yaw = None
        self._texture = None
        self._rect = None
        self._build_heart()
        self._init_canvas()
        self._bind_size()

    def _build_heart(self):
        # измеряем текст через Kivy Label-логику (CoreLabel)
        from kivy.core.text import Label as CoreLabel

        def measure(text, group):
            lbl = CoreLabel(text=text, font_size=100)
            lbl.refresh()
            return lbl.texture.size[0]

        self.sprites_measure = measure
        self.heart = Heart(HEART_WIDTH * MAX_WIDTH / 2, measure)
        self.k = 1.0
        self.focal = HEART_WIDTH * MAX_WIDTH / 2 * CAMERA_DISTANCE
        self.center = (MAX_WIDTH / 2, CENTER_Y * 1920)
        key = np.array(KEY_LIGHT, np.float32)
        self.key = key / np.linalg.norm(key)
        self.sprites = Sprites(self.heart)

    def _init_canvas(self):
        with self.canvas:
            self._color = Color(0, 0, 0, 1)
            self._rect = Rectangle(pos=self.pos, size=self.size)

    def _bind_size(self):
        self.bind(size=self._on_size)

    def _on_size(self, *args):
        w, h = self.size
        if w < 1 or h < 1:
            return
        self.k = w / 1080
        self.center = (w / 2, CENTER_Y * h)
        self.focal = HEART_WIDTH * w / 2 * CAMERA_DISTANCE
        self._rect.pos = self.pos
        self._rect.size = self.size
        self._last_yaw = None

    def _project(self, points):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x = points[:, 0] * c + points[:, 2] * s
        z = -points[:, 0] * s + points[:, 2] * c
        y = points[:, 1]
        depth = np.maximum(CAMERA_DISTANCE - z, 0.6)
        zoom = self.focal / depth
        return self.center[0] + x * zoom, self.center[1] - y * zoom, z, CAMERA_DISTANCE / depth

    def update_frame(self):
        if self._last_yaw is not None and abs(self.yaw - self._last_yaw) < 1e-4:
            return
        w, h = int(self.width), int(self.height)
        if w < 1 or h < 1:
            return
        # ограничиваем внутреннее разрешение
        scale = min(1.0, MAX_WIDTH / w)
        iw, ih = max(1, int(w * scale)), max(1, int(h * scale))
        self.k = iw / 1080
        self.center = (iw / 2, CENTER_Y * ih)
        self.focal = HEART_WIDTH * iw / 2 * CAMERA_DISTANCE

        # рисуем в numpy-массив (BGRA/RGBA)
        canvas = np.zeros((ih, iw, 3), dtype=np.uint8)

        self._draw_words(canvas)
        self._draw_sparkles(canvas)
        self._glow(canvas)
        self._draw_hud(canvas)

        # отправляем в Kivy Texture
        if self._texture is None or self._texture.size != (iw, ih):
            self._texture = Texture.create(size=(iw, ih), colorfmt='rgb')
        self._texture.blit_buffer(canvas.tobytes(), colorfmt='rgb', bufferfmt='ubyte')
        self._texture.flip_vertical()
        self._rect.texture = self._texture
        self._rect.pos = self.pos
        self._rect.size = self.size
        self._last_yaw = self.yaw

    # ---------- отрисовка ----------
    def _draw_words(self, canvas):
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
        for i in order:
            sprite = self.sprites.get(heart.phrase[i], sizes[i], folds[i], levels[i])
            if sprite is None:
                continue
            sh, sw = sprite.shape[:2]
            x0 = int(round(sx[i] - sw / 2))
            y0 = int(round(sy[i] - sh / 2))
            self._blit_add(canvas, sprite, x0, y0)

    def _draw_sparkles(self, canvas):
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
        for i in np.flatnonzero(levels > 1):
            sprite = self.sprites.sparkle(size[i], levels[i])
            sh, sw = sprite.shape[:2]
            x0 = int(round(sx[i] - sw / 2))
            y0 = int(round(sy[i] - sh / 2))
            self._blit_add(canvas, sprite, x0, y0)

    def _blit_add(self, dst, src, x0, y0):
        h, w = dst.shape[:2]
        sh, sw = src.shape[:2]
        x1, y1 = x0 + sw, y0 + sh
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(w, x1), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        s = src[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        d = dst[cy0:cy1, cx0:cx1]
        d[:] = np.clip(d.astype(np.int16) + s.astype(np.int16), 0, 255).astype(np.uint8)

    def _glow(self, canvas):
        h, w = canvas.shape[:2]
        # быстрый downsample через slicing
        for shrink, gain in ((4, GLOW), (12, GLOW * GLOW_WIDE)):
            sw, sh = max(1, w // shrink), max(1, h // shrink)
            small = canvas[::shrink, ::shrink][:sh, :sw].astype(np.float32)
            neon = small.max(axis=2, keepdims=True) * (1.3 * gain / 255.0) * np.array(NEON_GLOW, np.float32)
            neon = np.clip(neon, 0, 255).astype(np.uint8)
            # простой upsample nearest и add
            up = np.repeat(np.repeat(neon, shrink, axis=0), shrink, axis=1)
            uh, uw = min(h, up.shape[0]), min(w, up.shape[1])
            dst = canvas[:uh, :uw].astype(np.int16)
            canvas[:uh, :uw] = np.clip(dst + up[:uh, :uw].astype(np.int16), 0, 255).astype(np.uint8)

    def _draw_hud(self, canvas):
        # HUD текстом через Kivy CoreLabel
        from kivy.core.text import Label as CoreLabel
        h, w = canvas.shape[:2]
        margin = round(HUD_MARGIN * self.k)
        lines = (
            (USERNAME, HUD_COLOR),
            (f"rotation {TURN:06.2f}° glow {GLOW:4.0%}", HUD_DIM),
            (f"languages {len(PHRASES)} words {len(self.heart.phrase)}", HUD_DIM),
        )
        line_h = 30
        top = h - margin - line_h * len(lines)
        for i, (text, color) in enumerate(lines):
            lbl = CoreLabel(text=text, font_size=max(11, round(HUD_SIZE * self.k)), color=(*color, 255))
            lbl.refresh()
            tex = lbl.texture
            if tex is None:
                continue
            tex_pixels = np.frombuffer(tex.pixels, dtype=np.uint8).reshape(tex.size[1], tex.size[0], 4)
            # CoreLabel texture bottom-up; переворачиваем
            tex_pixels = tex_pixels[::-1]
            self._blit_alpha(canvas, tex_pixels, margin, top + i * line_h)

    def _blit_alpha(self, dst, src, x0, y0):
        h, w = dst.shape[:2]
        sh, sw = src.shape[:2]
        x1, y1 = x0 + sw, y0 + sh
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(w, x1), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        s = src[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        a = s[:, :, 3:4].astype(np.float32) / 255.0
        rgb = s[:, :, :3].astype(np.float32)
        d = dst[cy0:cy1, cx0:cx1].astype(np.float32)
        dst[cy0:cy1, cx0:cx1] = np.clip(d * (1 - a) + rgb * a, 0, 255).astype(np.uint8)

    # ---------- ввод ----------
    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            touch.grab(self)
            self._last_touch_x = touch.x
            return True
        return False

    def on_touch_move(self, touch):
        if touch.grab_current is self:
            dx = touch.x - self._last_touch_x
            self._last_touch_x = touch.x
            self.yaw += dx * 0.008
            return True
        return False

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            return True
        return False


# ---------- Спрайты (кэш numpy) ----------
class Sprites:
    def __init__(self, heart):
        self.heart = heart
        self.cache = {}
        self.texts = list(PHRASES)
        self.sparkle_cache = {}
        self.shape_cache = {}

    def sparkle(self, size, light):
        key = (size, light)
        sprite = self.sparkle_cache.get(key)
        if sprite is None:
            shape = self.shape_cache.get(size)
            if shape is None:
                shape = sparkle_shape(size)
                self.shape_cache[size] = shape
            color = np.array(STAR_COLOR, np.float32) * light / (COLOR_LEVELS - 1)
            sprite = np.round(shape[:, :, None] * color).astype(np.uint8)
            self.sparkle_cache[key] = sprite
        return sprite

    def get(self, text_id, size, squash, light):
        key = (text_id, size, squash, light)
        sprite = self.cache.get(key)
        if sprite is not None:
            return sprite
        # рендер текста через Kivy CoreLabel
        from kivy.core.text import Label as CoreLabel
        text, group = self.texts[text_id]
        lbl = CoreLabel(text=text, font_size=size)
        lbl.refresh()
        tex = lbl.texture
        if tex is None:
            return None
        pixels = np.frombuffer(tex.pixels, dtype=np.uint8).reshape(tex.size[1], tex.size[0], 4)[::-1]
        rgb = pixels[:, :, :3].astype(np.float32)
        alpha = pixels[:, :, 3:4].astype(np.float32) / 255.0
        color = np.array(palette_color(light / (COLOR_LEVELS - 1)), np.float32)
        out = (rgb * color / 255.0 * alpha)
        sprite = np.clip(out, 0, 255).astype(np.uint8)
        if len(self.cache) > CACHE_LIMIT:
            self.cache.clear()
        self.cache[key] = sprite
        return sprite


# ---------- Приложение ----------
class HeartApp(App):
    def build(self):
        Window.clearcolor = (0, 0, 0, 1)
        self.canvas_widget = HeartCanvas()
        Clock.schedule_interval(self._tick, 1.0 / TARGET_FPS)
        return self.canvas_widget

    def _tick(self, dt):
        self.canvas_widget.update_frame()


if __name__ == "__main__":
    HeartApp().run()
