# -*- coding: utf-8 -*-
"""
《守山人的第二双眼睛》程序化分层插画动画渲染器
使用 Python + Pillow + NumPy 离线渲染 1280x720 画面（12fps 独特帧 -> FFmpeg 24fps H.264 输出），
并合成为完整约20分钟（1200秒）横屏 16:9 简体中文字幕成片 MP4。
全程无外部网络调用、无第三方版权图片或视频素材。
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from script_data import EPISODES, FILM_META

W, H = FILM_META["width"], FILM_META["height"]
RENDER_FPS = FILM_META["render_fps"]
OUT_FPS = FILM_META["output_fps"]
STRIP_W = 1560  # extra width for smooth parallax camera pan

FONT_SANS_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_SERIF_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
FONT_SERIF_REG = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
CJK_SC_INDEX = 2  # Verified SC index on system Noto CJK TTC fonts

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size, index=CJK_SC_INDEX)
    return _FONT_CACHE[key]


PALETTES = {
    "harbin_night": {
        "sky_top": (10, 18, 38),
        "sky_mid": (20, 36, 68),
        "sky_bot": (42, 62, 92),
        "far_mtn": (18, 30, 54, 255),
        "mid_mtn": (14, 24, 44, 255),
        "ground": (34, 48, 70, 255),
        "ground_hi": (66, 92, 125, 255),
        "accent": (90, 225, 245),
        "warm": (255, 196, 110),
    },
    "winter_dawn": {
        "sky_top": (32, 58, 102),
        "sky_mid": (104, 134, 174),
        "sky_bot": (236, 188, 158),
        "far_mtn": (98, 120, 155, 255),
        "mid_mtn": (62, 82, 116, 255),
        "ground": (212, 224, 238, 255),
        "ground_hi": (244, 248, 254, 255),
        "accent": (80, 220, 245),
        "warm": (255, 200, 120),
    },
    "ice_blue_cold": {
        "sky_top": (26, 46, 74),
        "sky_mid": (66, 96, 130),
        "sky_bot": (132, 162, 190),
        "far_mtn": (58, 82, 112, 255),
        "mid_mtn": (38, 60, 88, 255),
        "ground": (175, 202, 224, 255),
        "ground_hi": (218, 236, 248, 255),
        "accent": (110, 228, 255),
        "warm": (255, 180, 96),
    },
    "cabin_warm": {
        "sky_top": (34, 22, 16),
        "sky_mid": (58, 36, 22),
        "sky_bot": (84, 52, 30),
        "far_mtn": (42, 28, 18, 255),
        "mid_mtn": (64, 42, 26, 255),
        "ground": (48, 32, 20, 255),
        "ground_hi": (92, 62, 36, 255),
        "accent": (90, 225, 245),
        "warm": (255, 174, 82),
    },
    "winter_crisp_blue": {
        "sky_top": (24, 72, 138),
        "sky_mid": (82, 146, 208),
        "sky_bot": (198, 226, 246),
        "far_mtn": (92, 132, 178, 255),
        "mid_mtn": (52, 86, 130, 255),
        "ground": (220, 234, 248, 255),
        "ground_hi": (250, 253, 255, 255),
        "accent": (74, 220, 245),
        "warm": (255, 214, 132),
    },
    "blizzard_dusk": {
        "sky_top": (22, 28, 48),
        "sky_mid": (52, 62, 92),
        "sky_bot": (106, 118, 146),
        "far_mtn": (44, 54, 80, 255),
        "mid_mtn": (30, 38, 60, 255),
        "ground": (146, 162, 188, 255),
        "ground_hi": (196, 210, 230, 255),
        "accent": (255, 190, 74),
        "warm": (255, 172, 70),
    },
    "rescue_night": {
        "sky_top": (10, 16, 32),
        "sky_mid": (22, 34, 62),
        "sky_bot": (48, 66, 98),
        "far_mtn": (20, 30, 52, 255),
        "mid_mtn": (14, 24, 42, 255),
        "ground": (118, 138, 166, 255),
        "ground_hi": (166, 186, 212, 255),
        "accent": (255, 186, 68),
        "warm": (255, 168, 72),
    },
    "spring_thaw": {
        "sky_top": (56, 86, 114),
        "sky_mid": (122, 152, 172),
        "sky_bot": (204, 214, 212),
        "far_mtn": (76, 102, 118, 255),
        "mid_mtn": (54, 78, 86, 255),
        "ground": (98, 88, 74, 255),
        "ground_hi": (168, 174, 170, 255),
        "accent": (88, 224, 236),
        "warm": (235, 198, 128),
    },
    "flood_storm": {
        "sky_top": (12, 20, 34),
        "sky_mid": (24, 38, 56),
        "sky_bot": (46, 68, 86),
        "far_mtn": (18, 30, 44, 255),
        "mid_mtn": (14, 24, 34, 255),
        "ground": (52, 50, 46, 255),
        "ground_hi": (78, 88, 96, 255),
        "accent": (255, 102, 82),
        "warm": (255, 184, 78),
    },
    "golden_sunrise": {
        "sky_top": (36, 56, 106),
        "sky_mid": (184, 118, 96),
        "sky_bot": (252, 206, 132),
        "far_mtn": (98, 84, 114, 255),
        "mid_mtn": (56, 66, 78, 255),
        "ground": (74, 96, 72, 255),
        "ground_hi": (152, 166, 112, 255),
        "accent": (110, 240, 170),
        "warm": (255, 220, 130),
    },
}

SPEAKER_STYLES = {
    "旁白": ((215, 226, 242), (46, 62, 86)),
    "小岚": ((255, 214, 118), (94, 66, 24)),
    "周师傅": ((255, 176, 106), (92, 48, 22)),
    "踏雪": ((102, 234, 255), (16, 72, 92)),
    "阿凯": ((255, 148, 126), (96, 38, 30)),
}

HUD_COLORS = {
    "cyan": (84, 228, 252),
    "amber": (255, 196, 68),
    "red": (255, 86, 78),
    "green": (96, 238, 152),
}


def rrect(draw: ImageDraw.ImageDraw, box: List[float], radius: int = 4, **kwargs) -> None:
    x0, y0, x1, y1 = int(round(min(box[0], box[2]))), int(round(min(box[1], box[3]))), int(round(max(box[0], box[2]))), int(round(max(box[1], box[3])))
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1
    max_r = max(0, min((x1 - x0) // 2, (y1 - y0) // 2) - 1)
    r = max(0, min(int(radius), max_r))
    if r <= 0:
        draw.rectangle([x0, y0, x1, y1], **kwargs)
    else:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=r, **kwargs)


def make_sky_gradient(w: int, h: int, top: Tuple[int, int, int], mid: Tuple[int, int, int], bot: Tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arr = np.zeros((h, w, 3), dtype=np.float32)
    split = 0.52
    top_arr = np.array(top, dtype=np.float32)
    mid_arr = np.array(mid, dtype=np.float32)
    bot_arr = np.array(bot, dtype=np.float32)

    m1 = y <= split
    t1 = np.clip(y / split, 0.0, 1.0)
    t2 = np.clip((y - split) / (1.0 - split), 0.0, 1.0)
    col = np.where(m1, top_arr * (1.0 - t1) + mid_arr * t1, mid_arr * (1.0 - t2) + bot_arr * t2)
    arr[:, :, :] = col[:, None, :]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def draw_pine_tree(draw: ImageDraw.ImageDraw, cx: int, base_y: int, height: int, color: Tuple[int, int, int, int], snow: bool = True) -> None:
    trunk_w = max(4, height // 18)
    draw.rectangle([cx - trunk_w // 2, base_y - height // 5, cx + trunk_w // 2, base_y], fill=(38, 30, 26, color[3]))
    tiers = 5
    for i in range(tiers):
        frac = i / tiers
        ty = base_y - int(height * (0.20 + frac * 0.72))
        tw = int(height * (0.34 * (1.0 - frac * 0.68)))
        th = int(height * 0.28)
        pts = [(cx, ty - th), (cx - tw, ty), (cx + tw, ty)]
        draw.polygon(pts, fill=color)
        if snow:
            s_pts = [
                (cx, ty - th),
                (cx - int(tw * 0.72), ty - int(th * 0.30)),
                (cx - int(tw * 0.20), ty - int(th * 0.45)),
                (cx + int(tw * 0.25), ty - int(th * 0.35)),
                (cx + int(tw * 0.72), ty - int(th * 0.30)),
            ]
            draw.polygon(s_pts, fill=(228, 238, 248, min(230, color[3])))


def draw_birch_tree(draw: ImageDraw.ImageDraw, cx: int, base_y: int, height: int, width: int, rng: np.random.Generator, alpha: int = 255, snow_tint: bool = True) -> None:
    top_y = base_y - height
    bark = (224, 228, 232, alpha) if snow_tint else (214, 212, 202, alpha)
    shadow = (166, 176, 188, alpha) if snow_tint else (158, 154, 146, alpha)
    draw.polygon(
        [(cx - width // 2, base_y), (cx + width // 2, base_y), (cx + max(2, width // 3), top_y), (cx - max(2, width // 3), top_y)],
        fill=bark,
    )
    draw.polygon(
        [(cx + width // 8, base_y), (cx + width // 2, base_y), (cx + max(2, width // 3), top_y), (cx + 1, top_y)],
        fill=shadow,
    )
    # Characteristic black horizontal birch bark lenticels
    for y in range(top_y + 18, base_y - 10, max(12, height // 24)):
        if rng.random() < 0.75:
            bw = int(width * rng.uniform(0.35, 0.75))
            bx = cx - width // 2 + int(rng.uniform(0.05, 0.35) * width)
            draw.rectangle([bx, y, min(cx + width // 2 - 1, bx + bw), y + 2], fill=(44, 48, 56, alpha))
    # Subtle winter branches
    for side in (-1, 1):
        for b_i in range(3):
            by = top_y + int(height * (0.12 + b_i * 0.17))
            blen = int(width * (2.6 + b_i * 0.6))
            draw.line([(cx, by), (cx + side * blen, by - int(blen * 0.55))], fill=(140, 148, 158, alpha), width=2)


def draw_ranger_cabin(draw: ImageDraw.ImageDraw, x: int, base_y: int, scale: float = 1.0) -> None:
    cw = int(280 * scale)
    ch = int(145 * scale)
    top_y = base_y - ch
    # Timber log cabin body
    draw.rectangle([x, top_y, x + cw, base_y], fill=(78, 52, 34, 255), outline=(48, 32, 20, 255), width=2)
    for ly in range(top_y + 14, base_y, max(10, int(15 * scale))):
        draw.line([(x, ly), (x + cw, ly)], fill=(54, 36, 22, 255), width=2)
    # Pitched roof + thick snow cap
    roof_h = int(74 * scale)
    roof_pts = [(x - int(22 * scale), top_y + 6), (x + cw // 2, top_y - roof_h), (x + cw + int(22 * scale), top_y + 6)]
    draw.polygon(roof_pts, fill=(58, 42, 34, 255))
    snow_pts = [
        (x - int(26 * scale), top_y + 4),
        (x + cw // 2, top_y - roof_h - int(10 * scale)),
        (x + cw + int(26 * scale), top_y + 4),
        (x + cw + int(16 * scale), top_y + int(14 * scale)),
        (x + cw // 2, top_y - roof_h + int(12 * scale)),
        (x - int(16 * scale), top_y + int(14 * scale)),
    ]
    draw.polygon(snow_pts, fill=(238, 244, 252, 255))
    # Chimney
    chx = x + int(cw * 0.72)
    draw.rectangle([chx, top_y - roof_h - int(22 * scale), chx + int(24 * scale), top_y - int(20 * scale)], fill=(96, 62, 52, 255))
    # Warm glowing windows + wooden door
    for wx in (x + int(cw * 0.14), x + int(cw * 0.64)):
        ww, wh = int(46 * scale), int(44 * scale)
        wy = top_y + int(ch * 0.28)
        draw.rectangle([wx - 4, wy - 4, wx + ww + 4, wy + wh + 4], fill=(255, 198, 108, 70))
        draw.rectangle([wx, wy, wx + ww, wy + wh], fill=(255, 212, 126, 255), outline=(52, 34, 20, 255), width=3)
        draw.line([(wx + ww // 2, wy), (wx + ww // 2, wy + wh)], fill=(64, 42, 26, 255), width=2)
        draw.line([(wx, wy + wh // 2), (wx + ww, wy + wh // 2)], fill=(64, 42, 26, 255), width=2)
    dx = x + int(cw * 0.42)
    dw, dh = int(42 * scale), int(84 * scale)
    draw.rectangle([dx, base_y - dh, dx + dw, base_y], fill=(60, 38, 24, 255), outline=(40, 24, 14, 255), width=2)
    # Signboard: 北岭三号护林站
    draw.rectangle([x + int(cw * 0.28), top_y - int(8 * scale), x + int(cw * 0.72), top_y + int(16 * scale)], fill=(44, 66, 52, 255), outline=(210, 220, 212, 255), width=1)


def build_scene_layers(scene_type: str, palette_key: str, seed: int) -> Dict[str, Image.Image]:
    """Pre-render static parallax strips ONCE per episode for blistering render speed."""
    pal = PALETTES[palette_key]
    rng = np.random.default_rng(seed)

    sky = make_sky_gradient(STRIP_W, H, pal["sky_top"], pal["sky_mid"], pal["sky_bot"])
    sky_draw = ImageDraw.Draw(sky, "RGBA")

    # Atmospheric celestial / ambient backdrop details
    if palette_key in ("harbin_night", "rescue_night", "flood_storm"):
        # Faint crisp winter stars (not in heavy rain)
        if palette_key != "flood_storm":
            for _ in range(95):
                sx = int(rng.integers(0, STRIP_W))
                sy = int(rng.integers(10, 340))
                r = int(rng.integers(1, 3))
                a = int(rng.integers(80, 210))
                sky_draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(220, 236, 255, a))
        if scene_type == "lab_harbin":
            # Distant Harbin glowing skyline outside lab window
            for bx in range(40, STRIP_W, 56):
                bw = int(rng.integers(30, 54))
                bh = int(rng.integers(85, 220))
                by = 450 - bh
                sky_draw.rectangle([bx, by, bx + bw, 460], fill=(16, 28, 52, 235))
                for wy in range(by + 12, 430, 16):
                    for wx in range(bx + 6, bx + bw - 8, 12):
                        if rng.random() < 0.42:
                            wc = (255, 214, 134, 185) if rng.random() < 0.7 else (110, 218, 255, 165)
                            sky_draw.rectangle([wx, wy, wx + 6, wy + 7], fill=wc)
    elif palette_key in ("winter_dawn", "winter_crisp_blue", "golden_sunrise"):
        # Sun glow & disc blended cleanly directly onto RGB sky
        sun_x = int(STRIP_W * (0.64 if palette_key == "golden_sunrise" else 0.72))
        sun_y = 248 if palette_key == "golden_sunrise" else (215 if palette_key == "winter_dawn" else 135)
        sun_col = (255, 224, 138) if palette_key == "golden_sunrise" else (255, 236, 198)
        for rad, alp in [(260, 24), (185, 42), (118, 70), (66, 135), (36, 245)]:
            sky_draw.ellipse([sun_x - rad, sun_y - rad, sun_x + rad, sun_y + rad], fill=sun_col + (alp,))
        if palette_key == "golden_sunrise":
            # Crepuscular golden sunbeams sweeping across the forest valley
            for ang in (-0.55, -0.32, -0.10, 0.12, 0.34):
                x2 = sun_x + int(math.sin(ang) * 900)
                x3 = sun_x + int(math.sin(ang + 0.12) * 900)
                sky_draw.polygon([(sun_x, sun_y), (x2, H), (x3, H)], fill=(255, 228, 152, 34))

    far = Image.new("RGBA", (STRIP_W, H), (0, 0, 0, 0))
    far_d = ImageDraw.Draw(far, "RGBA")
    mid = Image.new("RGBA", (STRIP_W, H), (0, 0, 0, 0))
    mid_d = ImageDraw.Draw(mid, "RGBA")
    fg = Image.new("RGBA", (STRIP_W, H), (0, 0, 0, 0))
    fg_d = ImageDraw.Draw(fg, "RGBA")

    if scene_type == "lab_harbin":
        # Interior robotics lab framing large frosted winter window
        # Back wall & tall panoramic window frame
        far_d.rectangle([0, 0, STRIP_W, 92], fill=(20, 30, 48, 255))
        far_d.rectangle([0, 465, STRIP_W, H], fill=(24, 34, 52, 255))
        for mx in range(0, STRIP_W, 310):
            far_d.rectangle([mx, 80, mx + 24, 470], fill=(18, 28, 44, 255))
        # Subtle cyan CAD/blueprint grid on right glass wall
        for gx in range(920, 1460, 28):
            mid_d.line([(gx, 120), (gx, 420)], fill=(70, 210, 245, 24), width=1)
        for gy in range(120, 420, 28):
            mid_d.line([(920, gy), (1460, gy)], fill=(70, 210, 245, 24), width=1)
        # Warm desk lamp fixture & glow drawn cleanly on sky backdrop BEFORE desk/monitors
        sky_draw.ellipse([155, 250, 355, 450], fill=(255, 204, 120, 44))
        # Lab workbench & glowing monitors
        mid_d.rectangle([180, 430, 620, 560], fill=(34, 46, 68, 255), outline=(66, 92, 124, 255), width=2)
        for mon_x in (240, 370):
            mid_d.rectangle([mon_x, 340, mon_x + 112, 412], fill=(12, 26, 44, 255), outline=(88, 220, 245, 220), width=2)
            # Simulated terrain heatmap curves inside monitor
            for bar_i in range(6):
                bh = int(rng.integers(14, 52))
                bc = (84, 228, 252, 220) if bar_i < 4 else (255, 192, 74, 235)
                mid_d.rectangle([mon_x + 10 + bar_i * 15, 404 - bh, mon_x + 21 + bar_i * 15, 404], fill=bc)
            mid_d.rectangle([mon_x + 48, 412, mon_x + 64, 430], fill=(64, 78, 98, 255))
        # Lab desk lamp silhouette
        mid_d.line([(205, 430), (192, 365), (218, 345)], fill=(120, 140, 165, 255), width=4)
        mid_d.polygon([(208, 342), (236, 354), (222, 362)], fill=(255, 214, 130, 255))
        # Lab test floor + anti-slip calibration tiles
        fg_d.polygon([(0, 515), (STRIP_W, 515), (STRIP_W, H), (0, H)], fill=(30, 42, 62, 255))
        fg_d.line([(0, 515), (STRIP_W, 515)], fill=(86, 124, 162, 255), width=3)
        # Perspective test grid lines on floor
        for fx in range(-200, STRIP_W + 200, 120):
            fg_d.line([(fx, 515), (fx - 180, H)], fill=(70, 180, 215, 55), width=2)
        for fy in (548, 588, 636, 690):
            fg_d.line([(0, fy), (STRIP_W, fy)], fill=(70, 180, 215, 45), width=1)
        # Simulated ice calibration plate in floor center
        fg_d.polygon([(700, 560), (980, 560), (1030, 628), (660, 628)], fill=(120, 205, 245, 95), outline=(140, 232, 255, 200))

    elif scene_type == "ranger_cabin":
        # Cozy interior timber walls drawn on RGB sky so warm hearth glow alpha-blends naturally!
        for py in range(0, 535, 36):
            shade = 48 + (py // 36) % 2 * 7
            sky_draw.rectangle([0, py, STRIP_W, py + 34], fill=(shade + 22, shade, shade - 14, 255))
            sky_draw.line([(0, py + 34), (STRIP_W, py + 34)], fill=(34, 22, 14, 255), width=2)
        # Warm amber hearth glow from cast-iron wood stove blended onto timber walls
        sky_draw.ellipse([40, 200, 500, 620], fill=(255, 148, 46, 54))
        sky_draw.ellipse([125, 305, 395, 550], fill=(255, 186, 82, 74))
        # Snowy night window on right-center showing blue winter forest
        wx0, wy0, wx1, wy1 = 880, 118, 1260, 365
        far_d.rectangle([wx0, wy0, wx1, wy1], fill=(20, 38, 70, 255))
        for tx in range(wx0 + 25, wx1 - 15, 48):
            draw_pine_tree(far_d, tx, wy1, int(rng.integers(100, 170)), (16, 30, 52, 255), snow=True)
        far_d.rectangle([wx0, wy0, wx1, wy1], outline=(52, 34, 20, 255), width=10)
        far_d.line([(wx0 + (wx1 - wx0) // 2, wy0), (wx0 + (wx1 - wx0) // 2, wy1)], fill=(52, 34, 20, 255), width=6)
        far_d.line([(wx0, wy0 + (wy1 - wy0) // 2), (wx1, wy0 + (wy1 - wy0) // 2)], fill=(52, 34, 20, 255), width=6)
        # Cast-iron wood stove silhouette on left
        mid_d.rectangle([195, 345, 325, 535], fill=(38, 36, 38, 255), outline=(66, 62, 60, 255), width=3)
        mid_d.rectangle([244, 0, 276, 348], fill=(34, 34, 38, 255))
        mid_d.rectangle([222, 410, 298, 466], fill=(255, 154, 46, 255), outline=(80, 46, 22, 255), width=3)
        mid_d.polygon([(234, 462), (255, 420), (272, 450), (288, 426), (294, 462)], fill=(255, 226, 128, 255))
        # Large wooden workbench with old hand-drawn contour map & glowing laptop
        mid_d.rectangle([450, 435, 1180, 545], fill=(88, 58, 34, 255), outline=(54, 34, 18, 255), width=3)
        # Hand-drawn mountain map paper
        mid_d.polygon([(540, 444), (820, 444), (840, 492), (520, 492)], fill=(236, 222, 188, 255))
        for ci in range(4):
            mid_d.arc([575 + ci * 14, 450 + ci * 4, 775 - ci * 14, 488 - ci * 4], 0, 360, fill=(138, 86, 48, 200), width=2)
        # Laptop glowing cyan beside map
        mid_d.polygon([(875, 446), (995, 446), (1012, 488), (860, 488)], fill=(48, 60, 74, 255))
        mid_d.polygon([(882, 378), (992, 378), (996, 446), (878, 446)], fill=(18, 34, 52, 255), outline=(88, 226, 248, 230), width=2)
        # Timber floor
        fg_d.rectangle([0, 525, STRIP_W, H], fill=(56, 36, 22, 255))
        for fy in range(545, H, 28):
            fg_d.line([(0, fy), (STRIP_W, fy)], fill=(38, 24, 14, 255), width=2)

    else:
        # Outdoor Northeast Mountain / Forest / River / Flood / Sunrise scenes!
        # 1. Far layered mountain ridges
        m1_pts = [(0, H)]
        for x in range(0, STRIP_W + 40, 40):
            ridge = 305 - int(82 * math.sin(x * 0.0052 + seed) + 46 * math.cos(x * 0.011 + seed * 0.5))
            if scene_type == "ravine_rescue":
                # Dramatic V-shaped ravine walls framing center hollow
                center_dist = abs(x - STRIP_W * 0.52) / (STRIP_W * 0.5)
                ridge = int(385 - 240 * (center_dist ** 1.15) - 25 * math.sin(x * 0.018))
            m1_pts.append((x, ridge))
        m1_pts.append((STRIP_W, H))
        far_d.polygon(m1_pts, fill=pal["far_mtn"])

        # Mid mountain ridge
        m2_pts = [(0, H)]
        for x in range(0, STRIP_W + 36, 36):
            ridge = 385 - int(62 * math.sin(x * 0.0073 + seed + 1.8) + 34 * math.sin(x * 0.017))
            if scene_type == "ravine_rescue":
                center_dist = abs(x - STRIP_W * 0.52) / (STRIP_W * 0.5)
                ridge = int(435 - 190 * (center_dist ** 1.2))
            m2_pts.append((x, ridge))
        m2_pts.append((STRIP_W, H))
        far_d.polygon(m2_pts, fill=pal["mid_mtn"])

        # Distant snow-dusted forest band along mid ridge
        snow_trees = palette_key not in ("spring_thaw", "flood_storm", "golden_sunrise")
        tree_col = (28, 44, 62, 235) if palette_key in ("blizzard_dusk", "rescue_night", "flood_storm") else (38, 62, 74, 235)
        if palette_key == "golden_sunrise":
            tree_col = (40, 68, 52, 245)
        for tx in range(20, STRIP_W, 46):
            th = int(rng.integers(72, 138))
            ty = 475 + int(rng.integers(-16, 18))
            if scene_type == "snow_station" and 490 < tx < 880:
                continue  # clear space for ranger cabin
            draw_pine_tree(mid_d, tx, ty, th, tree_col, snow=snow_trees)

        # Northeast white birch trunks in midground for unmistakable regional character
        if scene_type in ("snow_station", "snow_ridge", "thaw_creek", "sunrise_forest", "blizzard_trail"):
            for bx in range(70, STRIP_W, 175):
                if scene_type == "snow_station" and 460 < bx < 920:
                    continue
                draw_birch_tree(
                    mid_d,
                    bx + int(rng.integers(-25, 25)),
                    520 + int(rng.integers(-12, 18)),
                    int(rng.integers(230, 340)),
                    int(rng.integers(14, 24)),
                    rng,
                    alpha=235,
                    snow_tint=snow_trees,
                )

        if scene_type == "snow_station":
            draw_ranger_cabin(mid_d, 540, 498, scale=1.08)

        # 2. Foreground terrain (snow trail, frozen black-ice river, ravine, thawing creek, flood embankment, sunrise ridge)
        g_pts = [(0, H)]
        for x in range(0, STRIP_W + 40, 40):
            gy = 512 + int(16 * math.sin(x * 0.006 + seed))
            if scene_type == "snow_ridge":
                gy = 532 - int(45 * ((x / STRIP_W) - 0.5)) + int(10 * math.sin(x * 0.01))
            elif scene_type == "flood_night":
                gy = 492 + int(12 * math.sin(x * 0.008))
            g_pts.append((x, gy))
        g_pts.append((STRIP_W, H))
        fg_d.polygon(g_pts, fill=pal["ground"])

        # Highlight contour edge on top of ground
        edge_pts = g_pts[1:-1]
        for idx in range(len(edge_pts) - 1):
            fg_d.line([edge_pts[idx], edge_pts[idx + 1]], fill=pal["ground_hi"], width=6)

        if scene_type == "ice_river":
            # Winding glossy black-ice river channel cutting across lower foreground
            river_poly = [
                (0, 565), (420, 545), (860, 560), (1280, 540), (STRIP_W, 558),
                (STRIP_W, 668), (1180, 682), (760, 650), (340, 675), (0, 650),
            ]
            fg_d.polygon(river_poly, fill=(56, 98, 138, 240))
            # Glossy dark-ice mirror sheen patch where Taxue slips
            fg_d.polygon([(580, 560), (1040, 555), (1090, 636), (540, 642)], fill=(38, 72, 112, 230))
            for cx in range(600, 1020, 55):
                fg_d.line([(cx, 566), (cx + 42, 626)], fill=(195, 232, 255, 135), width=2)
            # Subtle white cracks inside black ice
            fg_d.line([(680, 582), (745, 598), (795, 588), (865, 616)], fill=(215, 240, 255, 190), width=2)

        elif scene_type == "snow_ridge":
            # Concealed ice sheen patch on right-center + pine needle dark grip trail curving beside it
            fg_d.ellipse([660, 545, 1040, 628], fill=(96, 152, 204, 155), outline=(160, 212, 248, 180), width=2)
            for nx in range(520, 1150, 24):
                ny = 516 + int(22 * math.sin((nx - 520) * 0.008))
                fg_d.ellipse([nx - 8, ny - 3, nx + 8, ny + 3], fill=(82, 72, 54, 175))

        elif scene_type == "ravine_rescue":
            # Deep snow fissure (fragile snow bridge zone) on left-center + fallen white birch trunk on right
            fg_d.polygon([(195, 558), (435, 558), (410, 668), (165, 668)], fill=(24, 38, 62, 235))
            fg_d.polygon([(190, 554), (260, 562), (320, 555), (380, 564), (440, 554), (426, 584), (198, 584)], fill=(182, 204, 228, 215))
            # Natural tapered fallen white birch trunk sheltering lost hiker
            fg_d.polygon([(875, 532), (1245, 488), (1252, 514), (888, 566)], fill=(214, 222, 228, 255))
            fg_d.polygon([(880, 548), (1248, 502), (1252, 514), (888, 566)], fill=(154, 168, 184, 255))
            fg_d.ellipse([868, 532, 896, 566], fill=(142, 120, 96, 255), outline=(92, 74, 58, 255), width=2)
            for bx in range(910, 1215, 26):
                by = int(544 - (bx - 880) * 0.12)
                fg_d.line([(bx, by - 6), (bx + 4, by + 10)], fill=(48, 54, 66, 235), width=2)

        elif scene_type == "thaw_creek":
            # Swollen spring-thaw muddy creek + drifting pale ice chunks + melting snow patches
            fg_d.polygon([(0, 565), (STRIP_W, 555), (STRIP_W, 675), (0, 685)], fill=(54, 82, 98, 245))
            for ix in range(120, STRIP_W, 180):
                iy = 588 + int(rng.integers(-12, 34))
                fg_d.polygon([(ix, iy), (ix + 46, iy - 6), (ix + 62, iy + 10), (ix + 12, iy + 14)], fill=(216, 228, 236, 220))
            for spx in range(80, STRIP_W, 210):
                fg_d.ellipse([spx, 516, spx + 115, 548], fill=(212, 222, 228, 170))

        elif scene_type == "flood_night":
            # Wet dark embankment top + swollen roaring river below + culvert & cracked bank
            fg_d.rectangle([0, 568, STRIP_W, H], fill=(24, 48, 66, 255))
            # Culvert stone arch & jammed logs on right-center
            cx0 = 960
            fg_d.pieslice([cx0, 505, cx0 + 140, 625], 180, 360, fill=(16, 22, 30, 255), outline=(88, 92, 96, 255), width=5)
            # Jammed fallen logs blocking culvert
            fg_d.line([(cx0 - 20, 562), (cx0 + 130, 536)], fill=(94, 66, 44, 255), width=11)
            fg_d.line([(cx0 + 18, 578), (cx0 + 150, 558)], fill=(78, 54, 36, 255), width=9)
            # Cracked embankment fissure highlighted near edge
            fg_d.line([(740, 512), (775, 534), (758, 552), (792, 568)], fill=(24, 18, 16, 255), width=4)

        elif scene_type == "sunrise_forest":
            # Rolling sunlit mountain meadow tufts + wooden overlook railing on right
            for fx in range(40, STRIP_W, 135):
                fy = 536 + int(12 * math.sin(fx * 0.02))
                fg_d.ellipse([fx, fy, fx + 150, fy + 44], fill=(92, 118, 74, 120))
            # Wooden overlook fence silhouette on right
            for px in range(960, 1460, 72):
                fg_d.rectangle([px, 474, px + 10, 548], fill=(74, 52, 34, 240))
            fg_d.rectangle([950, 486, 1470, 495], fill=(86, 62, 42, 245))
            fg_d.rectangle([950, 514, 1470, 521], fill=(74, 52, 34, 240))

    return {"sky": sky, "far": far, "mid": mid, "fg": fg}


def draw_taxue_robot(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    t: float,
    mode: str,
    scale: float = 1.0,
    facing: int = 1,
    hud_color: Tuple[int, int, int] = (84, 228, 252),
) -> None:
    """Draw consistent articulated quadruped robot '踏雪' with expressive visor, gait & terrain scan cone."""
    s = scale
    # Gait kinematics
    speed = 1.0
    bob = 0.0
    pitch = 0.0
    crouch = 0.0
    stride = 18.0

    if mode in ("idle", "idle_curious", "stand_ready", "calibrate", "learn_pulse", "stand_horizon"):
        speed = 0.0
        bob = math.sin(t * 2.4) * 2.5 * s
        if mode == "idle_curious":
            pitch = math.sin(t * 1.4) * 0.06
    elif mode == "walk_fast":
        speed = 7.8
        stride = 23.0
        bob = abs(math.sin(t * speed)) * 5.0 * s
    elif mode == "walk_normal":
        speed = 5.2
        stride = 18.0
        bob = abs(math.sin(t * speed)) * 3.8 * s
    elif mode in ("walk_cautious", "slush_walk", "flood_patrol"):
        speed = 2.6
        stride = 12.0
        crouch = 11.0 * s  # visibly lowered center of gravity!
        bob = abs(math.sin(t * speed)) * 2.2 * s
    elif mode == "slip_fall":
        # Dramatic slip wobble on black ice
        slip_wave = math.sin(t * 8.5)
        pitch = 0.24 + 0.08 * slip_wave
        crouch = 18.0 * s
        speed = 9.0
        stride = 26.0
        bob = 3.0 * slip_wave * s
    elif mode in ("recover", "deliver_warmth"):
        crouch = 10.0 * s
        bob = math.sin(t * 2.0) * 2.0 * s
    elif mode in ("scan_ahead", "guide_beam", "warn_stop", "alert_ready"):
        crouch = 5.0 * s if mode == "warn_stop" else 0.0
        bob = math.sin(t * 2.8) * 2.0 * s

    cx = x
    cy = y - 54 * s + crouch - bob

    # Ground contact shadow
    draw.ellipse([cx - 56 * s, y - 8 * s, cx + 56 * s, y + 10 * s], fill=(12, 20, 32, 115))

    # Volumetric Semantic Terrain-Risk Scan Cone / Guide Beam!
    if mode in ("walk_normal", "walk_cautious", "scan_ahead", "guide_beam", "slush_walk", "flood_patrol", "warn_stop", "deliver_warmth", "learn_pulse"):
        head_x = cx + facing * 46 * s
        head_y = cy - 6 * s
        beam_len = (230 if mode in ("guide_beam", "scan_ahead", "flood_patrol") else 165) * s
        pulse = 0.78 + 0.22 * math.sin(t * 4.5)
        ba = int((68 if mode == "guide_beam" else 48) * pulse)
        cone_pts = [
            (head_x, head_y),
            (head_x + facing * beam_len, y + 8 * s),
            (head_x + facing * (beam_len * 0.42), y + 12 * s),
        ]
        draw.polygon(cone_pts, fill=hud_color + (ba,))
        # Scanning laser sweep line on ground
        sweep = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 3.8))
        sx = head_x + facing * beam_len * sweep
        draw.ellipse([sx - 34 * s, y - 5 * s, sx + 34 * s, y + 11 * s], outline=hud_color + (185,), width=2)
        if mode == "guide_beam":
            # Crisp safe stepping markers projected on snow
            for step_i in range(4):
                gx = head_x + facing * (60 + step_i * 46) * s
                rrect(
                    draw,
                    [gx - 12 * s, y - 3 * s, gx + 12 * s, y + 5 * s],
                    radius=3,
                    fill=hud_color + (145,),
                )
        elif mode == "warn_stop":
            # Red hazard cross hatch projected ahead
            hx = head_x + facing * 115 * s
            draw.polygon(
                [(hx - 36 * s, y - 6 * s), (hx + 36 * s, y - 6 * s), (hx + 46 * s, y + 12 * s), (hx - 46 * s, y + 12 * s)],
                fill=(255, 76, 68, 92),
                outline=(255, 110, 96, 220),
            )

    def draw_leg(hip_dx: float, phase: float, is_back: bool) -> None:
        hx = cx + facing * hip_dx * s
        hy = cy + 12 * s + pitch * hip_dx * s
        if speed > 0.1:
            ang = math.sin(t * speed + phase)
            lift = max(0.0, -math.cos(t * speed + phase)) * 12.0 * s
        else:
            ang = 0.0
            lift = 0.0
        foot_x = hx + facing * (ang * stride * s)
        foot_y = y - lift
        # Two-segment knee bend (quadruped dog/cat reverse-knee aesthetic)
        knee_x = (hx + foot_x) * 0.5 - facing * (10.0 * s if hip_dx < 0 else -8.0 * s)
        knee_y = (hy + foot_y) * 0.5 - 4.0 * s
        leg_col = (146, 160, 178, 255) if is_back else (216, 226, 238, 255)
        joint_col = (54, 68, 86, 255) if is_back else (74, 92, 114, 255)
        lw = max(3, int(9 * s))
        draw.line([(hx, hy), (knee_x, knee_y)], fill=leg_col, width=lw)
        draw.line([(knee_x, knee_y), (foot_x, foot_y)], fill=leg_col, width=max(3, int(7 * s)))
        # Knee joint + rugged snow/mud foot pad
        r = max(3, int(5 * s))
        draw.ellipse([knee_x - r, knee_y - r, knee_x + r, knee_y + r], fill=joint_col)
        draw.ellipse([foot_x - 6 * s, foot_y - 4 * s, foot_x + 6 * s, foot_y + 4 * s], fill=(42, 50, 62, 255))

    # Back pair of legs (drawn behind chassis)
    draw_leg(-28, 0.0, True)
    draw_leg(24, math.pi, True)

    # Armored white & titanium chassis
    bx0, by0 = cx - 44 * s, cy - 16 * s
    bx1, by1 = cx + 44 * s, cy + 18 * s
    rrect(draw, [bx0, by0, bx1, by1], radius=int(14 * s), fill=(232, 240, 248, 255), outline=(92, 110, 132, 255), width=2)
    # Dark titanium lower belly armor & thermal battery pack on back
    rrect(draw, [bx0 + 6 * s, cy + 2 * s, bx1 - 6 * s, by1 - 2 * s], radius=int(7 * s), fill=(64, 78, 98, 255))
    # Dorsal sensor/thermal module (or orange warm rescue pack in Ep 6-7)
    pack_col = (242, 134, 58, 255) if mode == "deliver_warmth" else (78, 96, 118, 255)
    rrect(draw, [cx - 24 * s, by0 - 11 * s, cx + 18 * s, by0 + 4 * s], radius=int(5 * s), fill=pack_col, outline=(46, 58, 74, 255), width=2)
    # Side telemetry LED strip
    rrect(draw, [cx - 26 * s, cy - 6 * s, cx + 24 * s, cy + 1 * s], radius=3, fill=hud_color + (235,))

    # Articulated Head + Expressive Blinking Optical Visor
    hx0 = cx + facing * 34 * s
    hy0 = cy - 12 * s
    rrect(
        draw,
        [hx0 - 18 * s, hy0 - 14 * s, hx0 + 20 * s, hy0 + 13 * s],
        radius=int(9 * s),
        fill=(224, 234, 244, 255),
        outline=(84, 102, 124, 255),
        width=2,
    )
    # Dark optical visor screen
    vx0 = hx0 + (facing * 2 - 10) * s
    vx1 = hx0 + (facing * 12 + 8) * s
    rrect(draw, [min(vx0, vx1), hy0 - 9 * s, max(vx0, vx1), hy0 + 7 * s], radius=int(5 * s), fill=(18, 28, 42, 255))

    # Expressive blinking eyes inside visor (blinks briefly every 3.6s)
    blink_cycle = t % 3.6
    is_blink = 3.38 < blink_cycle < 3.52
    eye_h = 2 * s if is_blink else 6 * s
    ex = hx0 + facing * 6 * s
    rrect(draw, [ex - 7 * s, hy0 - eye_h * 0.5, ex - 1 * s, hy0 + eye_h * 0.5], radius=2, fill=hud_color + (255,))
    rrect(draw, [ex + 2 * s, hy0 - eye_h * 0.5, ex + 8 * s, hy0 + eye_h * 0.5], radius=2, fill=hud_color + (255,))

    # Small LIDAR dome on head
    rrect(draw, [hx0 - 7 * s, hy0 - 21 * s, hx0 + 7 * s, hy0 - 13 * s], radius=3, fill=(44, 58, 76, 255))
    draw.line([(hx0 - 5 * s, hy0 - 17 * s), (hx0 + 5 * s, hy0 - 17 * s)], fill=hud_color + (240,), width=2)

    # Front pair of legs (drawn over chassis)
    draw_leg(-24, math.pi, False)
    draw_leg(28, 0.0, False)

    # Slip alert sparks in Ep 3
    if mode == "slip_fall":
        for si in range(5):
            ang = t * 9.0 + si * 1.3
            px = cx + math.cos(ang) * 44 * s
            py = y - 12 * s - abs(math.sin(ang)) * 22 * s
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 96, 78, 220))


def draw_xiaolan(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    t: float,
    scale: float = 1.0,
    facing: int = 1,
    walking: bool = False,
    holding_tablet: bool = True,
    kneeling: bool = False,
) -> None:
    """Consistent character: 小岚 (young engineer, dark teal winter parka, warm ochre knit scarf, beanie + ponytail)."""
    s = scale
    bob = (abs(math.sin(t * 4.8)) * 3.5 if walking else math.sin(t * 2.1) * 1.5) * s
    swing = math.sin(t * 4.8) * 16.0 * s if walking else 0.0
    knee_drop = 34.0 * s if kneeling else 0.0

    # Ground shadow
    draw.ellipse([x - 28 * s, y - 6 * s, x + 28 * s, y + 8 * s], fill=(12, 20, 32, 110))

    hip_y = y - 64 * s + knee_drop - bob
    sh_y = hip_y - 54 * s
    head_y = sh_y - 20 * s

    # Legs & snow boots
    if kneeling:
        draw.line([(x - 6 * s, hip_y), (x + facing * 16 * s, y - 6 * s)], fill=(34, 44, 58, 255), width=max(5, int(11 * s)))
        draw.line([(x - 8 * s, hip_y), (x - facing * 14 * s, y - 4 * s)], fill=(26, 34, 46, 255), width=max(5, int(11 * s)))
    else:
        draw.line([(x - 5 * s, hip_y), (x - 5 * s - swing, y - 4 * s)], fill=(28, 38, 52, 255), width=max(5, int(11 * s)))
        draw.line([(x + 5 * s, hip_y), (x + 5 * s + swing, y - 4 * s)], fill=(38, 50, 68, 255), width=max(5, int(11 * s)))
        rrect(draw, [x - 11 * s - swing, y - 10 * s, x + 6 * s - swing, y + 2 * s], radius=3, fill=(46, 38, 34, 255))
        rrect(draw, [x - 1 * s + swing, y - 10 * s, x + 16 * s + swing, y + 2 * s], radius=3, fill=(56, 44, 38, 255))

    # Backpack silhouette
    bp_x = x - facing * 18 * s
    rrect(draw, [bp_x - 10 * s, sh_y + 4 * s, bp_x + 10 * s, hip_y - 4 * s], radius=int(6 * s), fill=(48, 60, 76, 255))

    # Winter parka torso (signature deep glacier teal)
    draw.polygon(
        [
            (x - 16 * s, sh_y),
            (x + 16 * s, sh_y),
            (x + 22 * s, hip_y + 10 * s),
            (x - 22 * s, hip_y + 10 * s),
        ],
        fill=(34, 78, 98, 255),
        outline=(22, 52, 68, 255),
    )

    # Warm ochre-gold scarf + animated wind-fluttering tail!
    rrect(draw, [x - 16 * s, sh_y - 6 * s, x + 16 * s, sh_y + 8 * s], radius=int(5 * s), fill=(236, 172, 64, 255))
    flutter = math.sin(t * 5.2) * 7.0 * s
    scarf_pts = [
        (x - facing * 8 * s, sh_y + 4 * s),
        (x - facing * 26 * s, sh_y + 16 * s + flutter),
        (x - facing * 20 * s, sh_y + 26 * s + flutter),
        (x - facing * 4 * s, sh_y + 10 * s),
    ]
    draw.polygon(scarf_pts, fill=(224, 154, 50, 255))

    # Head, face profile, navy knit beanie & dark ponytail
    draw.ellipse([x - 14 * s, head_y - 14 * s, x + 14 * s, head_y + 14 * s], fill=(238, 204, 178, 255))
    # Ponytail on back of head
    pt_x = x - facing * 13 * s
    draw.polygon(
        [(pt_x, head_y - 4 * s), (pt_x - facing * 14 * s, head_y + 14 * s + flutter * 0.4), (pt_x - facing * 5 * s, head_y + 18 * s)],
        fill=(26, 28, 38, 255),
    )
    # Beanie hat
    draw.pieslice([x - 16 * s, head_y - 18 * s, x + 16 * s, head_y + 12 * s], 180, 360, fill=(32, 48, 76, 255))
    rrect(draw, [x - 17 * s, head_y - 7 * s, x + 17 * s, head_y - 1 * s], radius=2, fill=(48, 72, 108, 255))

    # Arm + glowing cyan field tablet
    if holding_tablet:
        hand_x = x + facing * 28 * s
        hand_y = sh_y + 24 * s
        draw.line([(x + facing * 8 * s, sh_y + 10 * s), (hand_x, hand_y)], fill=(42, 92, 114, 255), width=max(4, int(9 * s)))
        # Tablet & soft cyan glow on her coat
        draw.polygon(
            [(hand_x - 3 * s, hand_y - 10 * s), (hand_x + facing * 14 * s, hand_y - 14 * s), (hand_x + facing * 16 * s, hand_y + 4 * s), (hand_x, hand_y + 7 * s)],
            fill=(26, 40, 56, 255),
            outline=(92, 232, 255, 255),
        )
        draw.ellipse([hand_x - 22 * s, hand_y - 24 * s, hand_x + 22 * s, hand_y + 18 * s], fill=(84, 228, 252, 34))
    else:
        draw.line([(x + facing * 6 * s, sh_y + 10 * s), (x + facing * 16 * s, hip_y - 2 * s)], fill=(42, 92, 114, 255), width=max(4, int(9 * s)))


def draw_zhou(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    t: float,
    scale: float = 1.0,
    facing: int = 1,
    walking: bool = False,
    flashlight: bool = False,
    kneeling: bool = False,
) -> None:
    """Consistent character: 老护林员周师傅 (taller sturdy silhouette, olive patrol coat, fur ear-flap hat 雷锋帽, staff/flashlight)."""
    s = scale * 1.08  # slightly taller & broader than Xiaolan
    bob = (abs(math.sin(t * 4.2)) * 3.2 if walking else math.sin(t * 1.9) * 1.4) * s
    swing = math.sin(t * 4.2) * 14.0 * s if walking else 0.0
    knee_drop = 34.0 * s if kneeling else 0.0

    draw.ellipse([x - 32 * s, y - 6 * s, x + 32 * s, y + 8 * s], fill=(12, 20, 32, 115))

    hip_y = y - 66 * s + knee_drop - bob
    sh_y = hip_y - 58 * s
    head_y = sh_y - 20 * s

    # Heavy winter trousers & patrol boots
    if kneeling:
        draw.line([(x - 6 * s, hip_y), (x + facing * 16 * s, y - 6 * s)], fill=(44, 46, 42, 255), width=max(6, int(13 * s)))
        draw.line([(x - 8 * s, hip_y), (x - facing * 14 * s, y - 4 * s)], fill=(34, 36, 32, 255), width=max(6, int(13 * s)))
    else:
        draw.line([(x - 6 * s, hip_y), (x - 6 * s - swing, y - 4 * s)], fill=(38, 42, 38, 255), width=max(6, int(13 * s)))
        draw.line([(x + 6 * s, hip_y), (x + 6 * s + swing, y - 4 * s)], fill=(48, 52, 46, 255), width=max(6, int(13 * s)))
        rrect(draw, [x - 13 * s - swing, y - 10 * s, x + 7 * s - swing, y + 2 * s], radius=3, fill=(38, 30, 24, 255))
        rrect(draw, [x - 1 * s + swing, y - 10 * s, x + 19 * s + swing, y + 2 * s], radius=3, fill=(48, 38, 30, 255))

    # Heavy forest-olive ranger coat
    draw.polygon(
        [
            (x - 20 * s, sh_y),
            (x + 20 * s, sh_y),
            (x + 26 * s, hip_y + 14 * s),
            (x - 26 * s, hip_y + 14 * s),
        ],
        fill=(56, 74, 54, 255),
        outline=(36, 48, 34, 255),
    )
    # Cross-body canvas satchel strap + patrol armband
    draw.line([(x - 14 * s, sh_y + 2 * s), (x + 16 * s, hip_y + 4 * s)], fill=(124, 88, 54, 255), width=max(3, int(5 * s)))
    draw.rectangle([x - 18 * s, sh_y + 18 * s, x - 6 * s, sh_y + 28 * s], fill=(208, 72, 54, 230))

    # Head & iconic Northeast fur-trimmed ear-flap hat (雷锋帽)
    draw.ellipse([x - 14 * s, head_y - 14 * s, x + 14 * s, head_y + 14 * s], fill=(218, 178, 148, 255))
    draw.pieslice([x - 17 * s, head_y - 20 * s, x + 17 * s, head_y + 12 * s], 180, 360, fill=(64, 76, 58, 255))
    # Fur visor & ear flaps
    rrect(draw, [x - 18 * s, head_y - 10 * s, x + 18 * s, head_y - 1 * s], radius=3, fill=(138, 122, 106, 255))
    rrect(draw, [x - 18 * s, head_y - 4 * s, x - 10 * s, head_y + 14 * s], radius=2, fill=(116, 102, 88, 255))
    rrect(draw, [x + 10 * s, head_y - 4 * s, x + 18 * s, head_y + 14 * s], radius=2, fill=(116, 102, 88, 255))

    # Arm holding wooden patrol staff OR flashlight casting warm beam
    hand_x = x + facing * 26 * s
    hand_y = sh_y + 26 * s
    draw.line([(x + facing * 12 * s, sh_y + 10 * s), (hand_x, hand_y)], fill=(66, 86, 62, 255), width=max(5, int(11 * s)))
    if flashlight:
        # Volumetric warm flashlight beam in blizzard / night scenes
        beam_len = 250 * s
        draw.polygon(
            [(hand_x, hand_y), (hand_x + facing * beam_len, hand_y - 42 * s), (hand_x + facing * beam_len, hand_y + 68 * s)],
            fill=(255, 224, 152, 48),
        )
        fx0 = min(hand_x - 4 * s, hand_x + facing * 12 * s)
        fx1 = max(hand_x - 4 * s, hand_x + facing * 12 * s)
        draw.rectangle([fx0, hand_y - 4 * s, fx1, hand_y + 4 * s], fill=(42, 46, 52, 255))
    else:
        # Sturdy wooden mountain patrol staff
        draw.line([(hand_x + facing * 4 * s, sh_y - 12 * s), (hand_x + facing * 10 * s, y + 2 * s)], fill=(122, 84, 52, 255), width=max(3, int(5 * s)))


def draw_hiker_akai(draw: ImageDraw.ImageDraw, x: float, y: float, t: float, scale: float = 1.0, huddled: bool = True) -> None:
    """Lost hiker 阿凯 in vivid rescue-orange parka (Ep 7)."""
    s = scale
    if huddled:
        shiver = math.sin(t * 14.0) * 1.4 * s
        draw.ellipse([x - 28 * s, y - 6 * s, x + 28 * s, y + 8 * s], fill=(12, 20, 32, 110))
        rrect(draw, [x - 22 * s + shiver, y - 54 * s, x + 22 * s + shiver, y - 4 * s], radius=int(14 * s), fill=(236, 110, 44, 255), outline=(168, 66, 24, 255), width=2)
        draw.ellipse([x - 13 * s + shiver, y - 74 * s, x + 13 * s + shiver, y - 48 * s], fill=(232, 198, 172, 255))
        draw.pieslice([x - 15 * s + shiver, y - 78 * s, x + 15 * s + shiver, y - 50 * s], 180, 360, fill=(44, 54, 72, 255))
    else:
        bob = abs(math.sin(t * 4.2)) * 2.5 * s
        swing = math.sin(t * 4.2) * 10.0 * s
        hip_y = y - 62 * s - bob
        sh_y = hip_y - 52 * s
        draw.line([(x - 5 * s, hip_y), (x - 5 * s - swing, y - 4 * s)], fill=(40, 46, 56, 255), width=max(5, int(11 * s)))
        draw.line([(x + 5 * s, hip_y), (x + 5 * s + swing, y - 4 * s)], fill=(50, 56, 68, 255), width=max(5, int(11 * s)))
        draw.polygon([(x - 17 * s, sh_y), (x + 17 * s, sh_y), (x + 21 * s, hip_y + 10 * s), (x - 21 * s, hip_y + 10 * s)], fill=(236, 110, 44, 255))
        draw.ellipse([x - 13 * s, sh_y - 32 * s, x + 13 * s, sh_y - 6 * s], fill=(232, 198, 172, 255))
        draw.pieslice([x - 15 * s, sh_y - 36 * s, x + 15 * s, sh_y - 10 * s], 180, 360, fill=(44, 54, 72, 255))


def draw_weather_particles(draw: ImageDraw.ImageDraw, weather: str, t: float, seed: int) -> None:
    """Fast deterministic atmospheric particles: snow, blizzard streaks, hearth embers, spring rain, sunrise motes."""
    if weather == "light_snow_window":
        for i in range(42):
            sx = ((i * 97 + seed * 31) % 1180) + 50 + math.sin(t * 0.9 + i) * 18
            sy = ((i * 53 + t * (28 + (i % 4) * 9)) % 355) + 95
            r = 2 + (i % 2)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(235, 244, 255, 165))
    elif weather in ("snow_gentle", "snow_sparkle"):
        for i in range(68):
            speed_y = 32 + (i % 5) * 14
            sx = (i * 73 + seed * 19 - t * (16 + (i % 3) * 10) + math.sin(t * 1.4 + i) * 20) % W
            sy = (i * 41 + t * speed_y) % H
            r = 2 + (i % 3)
            col = (255, 252, 232, 185) if (weather == "snow_sparkle" and i % 4 == 0) else (238, 246, 255, 180)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col)
    elif weather == "snow_wind":
        for i in range(80):
            sx = (i * 61 - t * (140 + (i % 4) * 35)) % W
            sy = (i * 37 + t * (75 + (i % 3) * 20)) % H
            draw.line([(sx, sy), (sx - 12, sy + 6)], fill=(232, 244, 255, 175), width=2)
    elif weather in ("blizzard_heavy", "blizzard_medium"):
        count = 135 if weather == "blizzard_heavy" else 92
        for i in range(count):
            spd = 360 + (i % 5) * 70
            sx = (i * 59 - t * spd) % (W + 80) - 40
            sy = (i * 31 + t * (115 + (i % 4) * 28)) % H
            ln = 24 + (i % 4) * 9
            alp = 175 if weather == "blizzard_heavy" else 145
            draw.line([(sx, sy), (sx - ln, sy + ln * 0.34)], fill=(236, 244, 255, alp), width=2)
        # Atmospheric whiteout fog veil
        veil_a = 42 if weather == "blizzard_heavy" else 24
        draw.rectangle([0, 0, W, H], fill=(214, 224, 238, veil_a))
    elif weather == "hearth_sparks":
        for i in range(28):
            sx = 180 + ((i * 29) % 260) + math.sin(t * 2.2 + i) * 16
            sy = 500 - ((i * 23 + t * (34 + (i % 4) * 10)) % 340)
            r = 2 + (i % 2)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 198, 92, 175))
    elif weather == "spring_mist":
        for i in range(6):
            mx = ((i * 260 + t * (14 + i * 3)) % (W + 400)) - 200
            my = 420 + (i % 3) * 48
            draw.ellipse([mx - 190, my - 26, mx + 190, my + 26], fill=(220, 232, 234, 34))
    elif weather == "rain_night":
        for i in range(125):
            sx = (i * 53 - t * 180) % W
            sy = (i * 47 + t * (480 + (i % 4) * 70)) % H
            draw.line([(sx, sy), (sx - 8, sy + 24)], fill=(182, 214, 238, 140), width=2)
        # Animated flood water streak ripples on bottom river
        for r_i in range(18):
            rx = (r_i * 85 - t * 160) % W
            ry = 582 + (r_i % 5) * 24
            draw.line([(rx, ry), (rx + 48, ry)], fill=(138, 178, 206, 95), width=2)
    elif weather == "golden_motes":
        for i in range(44):
            sx = (i * 89 + t * (12 + (i % 3) * 5) + math.sin(t + i) * 15) % W
            sy = (i * 53 - t * (9 + (i % 3) * 4)) % (H - 120)
            r = 2 + (i % 3)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 236, 168, 145))


def render_subtitle_patch(speaker: str, text: str) -> Image.Image:
    """Pre-render crisp Simplified Chinese subtitle pill ONCE per line."""
    pw, ph = 1120, 84
    img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    f_spk = get_font(FONT_SANS_BOLD, 21)
    f_txt = get_font(FONT_SANS_BOLD, 27)
    fg_col, bg_col = SPEAKER_STYLES.get(speaker, ((230, 236, 245), (45, 56, 72)))

    # Measure text width for snug centered dark translucent pill
    tb = d.textbbox((0, 0), text, font=f_txt)
    tw = tb[2] - tb[0]
    sb = d.textbbox((0, 0), speaker, font=f_spk)
    sw = sb[2] - sb[0] + 24
    total_w = min(pw - 24, sw + 18 + tw + 46)
    x0 = (pw - total_w) // 2
    x1 = x0 + total_w

    d.rounded_rectangle([x0, 12, x1, 74], radius=16, fill=(10, 16, 28, 198), outline=(140, 172, 206, 95), width=1)
    # Speaker tag pill
    sx0 = x0 + 18
    d.rounded_rectangle([sx0, 25, sx0 + sw, 61], radius=10, fill=bg_col + (235,), outline=fg_col + (180,), width=1)
    d.text((sx0 + 12, 28), speaker, font=f_spk, fill=fg_col + (255,))
    # Crisp main Simplified Chinese subtitle with subtle shadow
    tx = sx0 + sw + 16
    d.text((tx + 1, 26), text, font=f_txt, fill=(0, 0, 0, 200))
    d.text((tx, 25), text, font=f_txt, fill=(246, 250, 255, 255))
    return img


def render_hud_patch(ep_cn: str, ep_title: str, hud: dict) -> Tuple[Image.Image, Image.Image]:
    """Pre-render top-left chapter watermark and top-right semantic terrain HUD pill ONCE per beat."""
    # Top-left discrete episode badge
    wm = Image.new("RGBA", (310, 46), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wm, "RGBA")
    f_wm = get_font(FONT_SANS_BOLD, 18)
    label = f"{ep_cn} · {ep_title}"
    lb = wd.textbbox((0, 0), label, font=f_wm)
    bw = (lb[2] - lb[0]) + 32
    wd.rounded_rectangle([0, 4, bw, 40], radius=12, fill=(10, 18, 30, 165), outline=(140, 175, 210, 95), width=1)
    wd.text((16, 10), label, font=f_wm, fill=(232, 242, 252, 240))

    # Top-right compact semantic terrain-risk perception telemetry pill
    hw, hh = 328, 118
    hp = Image.new("RGBA", (hw, hh), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hp, "RGBA")
    col = HUD_COLORS.get(hud["color"], (84, 228, 252))
    f_hdr = get_font(FONT_SANS_BOLD, 15)
    f_val = get_font(FONT_SANS_REG, 15)
    f_big = get_font(FONT_SANS_BOLD, 17)

    hd.rounded_rectangle([0, 0, hw - 1, hh - 1], radius=14, fill=(10, 18, 30, 182), outline=col + (165,), width=2)
    hd.ellipse([14, 13, 24, 23], fill=col + (255,))
    hd.text((31, 9), "踏雪 · 语义地形风险感知", font=f_hdr, fill=col + (255,))
    hd.text((14, 34), f"地形：{hud['terrain']}", font=f_big, fill=(242, 248, 255, 255))

    # Risk bar
    risk = int(hud["risk"])
    hd.text((14, 62), f"风险 {risk:02d}%", font=f_val, fill=(208, 222, 238, 240))
    bar_x0, bar_y0, bar_x1, bar_y1 = 98, 67, hw - 18, 79
    hd.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=5, fill=(32, 46, 66, 220))
    fill_w = max(6, int((bar_x1 - bar_x0) * (risk / 100.0)))
    hd.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=5, fill=col + (240,))

    hd.text((14, 88), f"步速：{hud['speed']}  |  {hud['state']}", font=f_val, fill=col + (240,))
    return wm, hp


def apply_fade(img: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.995:
        return img
    if alpha <= 0.005:
        return Image.new("RGB", (W, H), (0, 0, 0))
    return Image.eval(img, lambda v: int(v * alpha))


def render_opening_frame(t: float, layers: Dict[str, Image.Image]) -> Image.Image:
    """00:00 - 00:15 Opening card: mandatory competition badge, theme unit, group, title."""
    pan = int(t * 4.5)
    frame = layers["sky"].crop((pan, 0, pan + W, H)).copy()
    far_c = layers["far"].crop((int(pan * 0.4), 0, int(pan * 0.4) + W, H))
    mid_c = layers["mid"].crop((int(pan * 0.75), 0, int(pan * 0.75) + W, H))
    fg_c = layers["fg"].crop((pan, 0, pan + W, H))
    frame.paste(far_c, (0, 0), far_c)
    frame.paste(mid_c, (0, 0), mid_c)
    frame.paste(fg_c, (0, 0), fg_c)

    # Draw directly onto RGB frame with RGBA mode for true SrcOver alpha blending!
    d = ImageDraw.Draw(frame, "RGBA")
    d.rectangle([0, 0, W, H], fill=(8, 14, 26, 162))
    draw_weather_particles(d, "snow_gentle", t, seed=7)

    # Animated Taxue silhouette walking calmly across bottom ridge in opening
    draw_taxue_robot(d, 220 + t * 28, 608, t, "walk_normal", scale=0.88, facing=1, hud_color=(84, 228, 252))

    # Top competition identification badge (required by rules!)
    f_ev = get_font(FONT_SANS_BOLD, 26)
    f_unit = get_font(FONT_SANS_BOLD, 22)
    f_title = get_font(FONT_SERIF_BOLD, 68)
    f_sub = get_font(FONT_SANS_REG, 24)
    f_note = get_font(FONT_SANS_REG, 19)

    ev_text = FILM_META["event_name"]
    unit_text = FILM_META["unit_name"]
    title_text = f"《{FILM_META['title']}》"

    if t >= 0.4:
        a1 = min(255, int(min(1.0, (t - 0.4) / 1.2) * 255))
        eb = d.textbbox((0, 0), ev_text, font=f_ev)
        ew = eb[2] - eb[0]
        rrect(d, [(W - ew) // 2 - 34, 82, (W + ew) // 2 + 34, 138], radius=24, fill=(14, 30, 56, int(a1 * 0.85)), outline=(100, 222, 248, a1), width=2)
        d.text(((W - ew) // 2, 93), ev_text, font=f_ev, fill=(238, 248, 255, a1))

        ub = d.textbbox((0, 0), unit_text, font=f_unit)
        uw = ub[2] - ub[0]
        d.text(((W - uw) // 2, 154), unit_text, font=f_unit, fill=(255, 212, 126, a1))

    if t >= 2.2:
        a2 = min(255, int(min(1.0, (t - 2.2) / 1.5) * 255))
        tb = d.textbbox((0, 0), title_text, font=f_title)
        tw = tb[2] - tb[0]
        d.text(((W - tw) // 2 + 3, 232), title_text, font=f_title, fill=(4, 10, 20, int(a2 * 0.8)))
        d.text(((W - tw) // 2, 229), title_text, font=f_title, fill=(250, 253, 255, a2))

        d.line([(W // 2 - 230, 334), (W // 2 + 230, 334)], fill=(96, 224, 248, int(a2 * 0.9)), width=2)
        sb = d.textbbox((0, 0), FILM_META["tagline"], font=f_sub)
        sw = sb[2] - sb[0]
        d.text(((W - sw) // 2 + 1, 353), FILM_META["tagline"], font=f_sub, fill=(4, 10, 18, int(a2 * 0.8)))
        d.text(((W - sw) // 2, 352), FILM_META["tagline"], font=f_sub, fill=(230, 242, 252, a2))

        nt = "十集连续公益科幻微短剧 · 哈尔滨 / 东北林海"
        nb = d.textbbox((0, 0), nt, font=f_note)
        nw = nb[2] - nb[0]
        d.text(((W - nw) // 2, 404), nt, font=f_note, fill=(188, 212, 236, int(a2 * 0.95)))

    fade = 1.0
    if t < 1.2:
        fade = t / 1.2
    elif t > 13.4:
        fade = max(0.0, (15.0 - t) / 1.6)
    return apply_fade(frame, fade)


def render_chapter_card(ep: dict, t: float, layers: Dict[str, Image.Image]) -> Image.Image:
    """6-second episode chapter title card."""
    pan = int(t * 7.0)
    frame = layers["sky"].crop((pan, 0, pan + W, H)).copy()
    far_c = layers["far"].crop((int(pan * 0.5), 0, int(pan * 0.5) + W, H))
    frame.paste(far_c, (0, 0), far_c)

    d = ImageDraw.Draw(frame, "RGBA")
    d.rectangle([0, 0, W, H], fill=(8, 14, 24, 172))
    draw_weather_particles(d, ep["weather"], t, seed=ep["num"] * 17)

    f_num = get_font(FONT_SANS_BOLD, 24)
    f_tit = get_font(FONT_SERIF_BOLD, 62)
    f_sub = get_font(FONT_SANS_REG, 24)
    f_loc = get_font(FONT_SANS_REG, 18)

    pal = PALETTES[ep["palette"]]
    acc = pal["accent"]

    num_txt = f"{ep['cn_num']}  /  共十集"
    nb = d.textbbox((0, 0), num_txt, font=f_num)
    d.text(((W - (nb[2] - nb[0])) // 2, 210), num_txt, font=f_num, fill=acc + (245,))

    tb = d.textbbox((0, 0), ep["title"], font=f_tit)
    d.text(((W - (tb[2] - tb[0])) // 2, 256), ep["title"], font=f_tit, fill=(248, 252, 255, 255))

    d.line([(W // 2 - 180, 354), (W // 2 + 180, 354)], fill=acc + (210,), width=2)

    sb = d.textbbox((0, 0), ep["subtitle"], font=f_sub)
    d.text(((W - (sb[2] - sb[0])) // 2, 376), ep["subtitle"], font=f_sub, fill=(224, 234, 246, 245))

    lb = d.textbbox((0, 0), ep["location"], font=f_loc)
    d.text(((W - (lb[2] - lb[0])) // 2, 434), ep["location"], font=f_loc, fill=(172, 194, 216, 220))

    fade = 1.0
    if t < 0.8:
        fade = t / 0.8
    elif t > 5.1:
        fade = max(0.0, (6.0 - t) / 0.9)
    return apply_fade(frame, fade)


def render_story_frame(
    ep: dict,
    beat_idx: int,
    beat_t: float,
    ep_t: float,
    layers: Dict[str, Image.Image],
    wm_patch: Image.Image,
    hud_patch: Image.Image,
    sub_patch: Optional[Image.Image],
) -> Image.Image:
    """Render one animated narrative frame using cached parallax layers + live character choreography."""
    beat = ep["beats"][beat_idx]
    p0, p1 = beat["pan"]
    frac = min(1.0, max(0.0, beat_t / 36.0))
    # Smooth ease pan offset centered inside STRIP_W
    base_pan = (STRIP_W - W) * 0.5 + (p0 + (p1 - p0) * frac)
    pan_sky = int(max(0, min(STRIP_W - W, base_pan * 0.35)))
    pan_far = int(max(0, min(STRIP_W - W, base_pan * 0.55)))
    pan_mid = int(max(0, min(STRIP_W - W, base_pan * 0.82)))
    pan_fg = int(max(0, min(STRIP_W - W, base_pan)))

    frame = layers["sky"].crop((pan_sky, 0, pan_sky + W, H)).copy()
    far_c = layers["far"].crop((pan_far, 0, pan_far + W, H))
    mid_c = layers["mid"].crop((pan_mid, 0, pan_mid + W, H))
    fg_c = layers["fg"].crop((pan_fg, 0, pan_fg + W, H))
    frame.paste(far_c, (0, 0), far_c)
    frame.paste(mid_c, (0, 0), mid_c)
    frame.paste(fg_c, (0, 0), fg_c)

    # Draw dynamic characters, volumetric lighting & particles directly on RGB frame (true alpha blending!)
    d = ImageDraw.Draw(frame, "RGBA")

    # Chimney smoke in snow_station scene
    if ep["scene_type"] == "snow_station":
        smoke_x = 742 - pan_mid
        for si in range(7):
            sy = 315 - ((si * 28 + ep_t * 24) % 190)
            sx = smoke_x + math.sin(ep_t * 1.1 + si) * 18 + (315 - sy) * 0.25
            sr = 10 + (315 - sy) * 0.14
            sa = max(0, int(95 * (1.0 - (315 - sy) / 195.0)))
            d.ellipse([sx - sr, sy - sr * 0.7, sx + sr, sy + sr * 0.7], fill=(224, 234, 246, sa))

    hud_col = HUD_COLORS.get(beat["hud"]["color"], (84, 228, 252))
    rmode = beat["robot_mode"]
    chars = beat["chars"]
    gy = 578  # primary ground baseline

    # Choreography per episode/beat for rich storytelling
    ep_num = ep["num"]
    if ep_num == 1:
        if beat_idx == 0:
            draw_xiaolan(d, 380, gy - 8, ep_t, 1.05, facing=1, walking=False, holding_tablet=True)
            draw_taxue_robot(d, 740, gy - 2, ep_t, "idle", 1.15, facing=-1, hud_color=hud_col)
        elif beat_idx == 1:
            rx = 520 + (frac * 320)
            draw_xiaolan(d, 310, gy - 6, ep_t, 1.05, facing=1, walking=False, holding_tablet=True)
            draw_taxue_robot(d, rx, gy + 4, ep_t, "walk_normal", 1.12, facing=1, hud_color=hud_col)
        else:
            draw_xiaolan(d, 500 + frac * 90, gy - 4, ep_t, 1.05, facing=1, walking=True, holding_tablet=False)
            draw_taxue_robot(d, 700 + frac * 90, gy, ep_t, "stand_ready", 1.08, facing=1, hud_color=hud_col)
    elif ep_num == 2:
        if beat_idx == 0:
            draw_xiaolan(d, 260 + frac * 220, gy, ep_t, 0.96, facing=1, walking=True, holding_tablet=False)
            draw_taxue_robot(d, 410 + frac * 220, gy + 4, ep_t, "walk_normal", 0.95, facing=1, hud_color=hud_col)
            draw_zhou(d, 870, gy - 4, ep_t, 0.98, facing=-1, walking=False, flashlight=False)
        elif beat_idx == 1:
            draw_xiaolan(d, 470, gy, ep_t, 1.0, facing=1, walking=False, holding_tablet=True)
            draw_taxue_robot(d, 640, gy + 6, ep_t, "idle_curious", 1.02, facing=1, hud_color=hud_col)
            draw_zhou(d, 835, gy, ep_t, 1.02, facing=-1, walking=False, flashlight=False)
        else:
            draw_zhou(d, 430, gy, ep_t, 1.0, facing=1, walking=False, flashlight=False)
            draw_xiaolan(d, 560, gy + 2, ep_t, 0.98, facing=1, walking=False, holding_tablet=True)
            draw_taxue_robot(d, 745, gy + 6, ep_t, "scan_ahead", 1.02, facing=1, hud_color=hud_col)
    elif ep_num == 3:
        if beat_idx == 0:
            draw_zhou(d, 250 + frac * 140, gy - 12, ep_t, 0.96, facing=1, walking=True, flashlight=False)
            draw_xiaolan(d, 380 + frac * 150, gy - 10, ep_t, 0.95, facing=1, walking=True, holding_tablet=True)
            draw_taxue_robot(d, 590 + frac * 240, gy + 12, ep_t, "walk_fast", 1.0, facing=1, hud_color=hud_col)
        elif beat_idx == 1:
            # Taxue skids on black ice while Zhou & Xiaolan rush forward!
            rx = 720 + math.sin(frac * math.pi * 0.7) * 95
            draw_xiaolan(d, 440 + frac * 80, gy - 6, ep_t, 0.98, facing=1, walking=True, holding_tablet=True)
            draw_zhou(d, 565 + frac * 90, gy - 4, ep_t, 1.0, facing=1, walking=True, flashlight=False)
            draw_taxue_robot(d, rx, gy + 16, ep_t, "slip_fall", 1.04, facing=1, hud_color=hud_col)
        else:
            draw_zhou(d, 540, gy + 6, ep_t, 1.02, facing=1, walking=False, kneeling=True)
            draw_xiaolan(d, 415, gy + 8, ep_t, 1.0, facing=1, walking=False, kneeling=True, holding_tablet=True)
            draw_taxue_robot(d, 740, gy + 14, ep_t, "recover", 1.04, facing=-1, hud_color=hud_col)
    elif ep_num == 4:
        # Warm cabin workshop calibration
        draw_zhou(d, 460, gy + 10, ep_t, 1.06, facing=1, walking=False, flashlight=False)
        draw_xiaolan(d, 635, gy + 10, ep_t, 1.04, facing=1, walking=False, holding_tablet=True)
        draw_taxue_robot(d, 875, gy + 14, ep_t, rmode, 1.10, facing=-1, hud_color=hud_col)
    elif ep_num == 5:
        if beat_idx == 0:
            draw_zhou(d, 260 + frac * 170, gy - 4, ep_t, 0.95, facing=1, walking=True)
            draw_xiaolan(d, 390 + frac * 175, gy - 2, ep_t, 0.94, facing=1, walking=True, holding_tablet=True)
            draw_taxue_robot(d, 580 + frac * 190, gy + 4, ep_t, "walk_normal", 0.98, facing=1, hud_color=hud_col)
        elif beat_idx == 1:
            # Cautious slowed-down gait crossing the black ice zone!
            draw_zhou(d, 310 + frac * 65, gy - 6, ep_t, 0.96, facing=1, walking=False)
            draw_xiaolan(d, 435 + frac * 65, gy - 4, ep_t, 0.95, facing=1, walking=False, holding_tablet=True)
            draw_taxue_robot(d, 595 + frac * 155, gy + 2, ep_t, "walk_cautious", 1.02, facing=1, hud_color=hud_col)
        else:
            draw_zhou(d, 340 + frac * 180, gy - 4, ep_t, 0.96, facing=1, walking=True)
            draw_xiaolan(d, 465 + frac * 180, gy - 2, ep_t, 0.95, facing=1, walking=True, holding_tablet=True)
            draw_taxue_robot(d, 740 + frac * 140, gy + 2, ep_t, "guide_beam", 1.02, facing=-1, hud_color=hud_col)
    elif ep_num == 6:
        if beat_idx == 0:
            draw_zhou(d, 440, gy, ep_t, 1.0, facing=1, walking=False, flashlight=True)
            draw_xiaolan(d, 580, gy + 2, ep_t, 0.98, facing=1, walking=False, holding_tablet=True)
            draw_taxue_robot(d, 775, gy + 6, ep_t, "alert_ready", 1.02, facing=1, hud_color=hud_col)
        else:
            dx = frac * 210
            draw_xiaolan(d, 250 + dx, gy, ep_t, 0.96, facing=1, walking=True, holding_tablet=True)
            draw_zhou(d, 395 + dx, gy - 2, ep_t, 0.98, facing=1, walking=True, flashlight=True)
            draw_taxue_robot(d, 610 + dx, gy + 4, ep_t, rmode, 1.0, facing=1, hud_color=hud_col)
    elif ep_num == 7:
        if beat_idx == 0:
            draw_xiaolan(d, 550, gy - 4, ep_t, 0.96, facing=-1, walking=False, holding_tablet=True)
            draw_zhou(d, 445, gy - 4, ep_t, 0.98, facing=-1, walking=False, flashlight=True)
            draw_taxue_robot(d, 355, gy + 4, ep_t, "warn_stop", 1.02, facing=-1, hud_color=hud_col)
        elif beat_idx == 1:
            draw_xiaolan(d, 430 + frac * 110, gy, ep_t, 0.96, facing=1, walking=True, holding_tablet=True)
            draw_zhou(d, 540 + frac * 115, gy - 2, ep_t, 0.98, facing=1, walking=True, flashlight=True)
            draw_taxue_robot(d, 725 + frac * 70, gy + 6, ep_t, "deliver_warmth", 1.0, facing=1, hud_color=hud_col)
            draw_hiker_akai(d, 935, gy + 2, ep_t, 1.0, huddled=True)
        else:
            dx = frac * 210
            draw_xiaolan(d, 230 + dx, gy, ep_t, 0.95, facing=1, walking=True, holding_tablet=True)
            draw_zhou(d, 370 + dx, gy - 2, ep_t, 0.97, facing=1, walking=True, flashlight=True)
            draw_hiker_akai(d, 435 + dx, gy, ep_t, 0.95, huddled=False)
            draw_taxue_robot(d, 640 + dx, gy + 4, ep_t, "guide_beam", 1.0, facing=1, hud_color=hud_col)
    elif ep_num == 8:
        if beat_idx == 0:
            draw_zhou(d, 320 + frac * 120, gy - 16, ep_t, 0.96, facing=1, walking=True)
            draw_xiaolan(d, 450 + frac * 120, gy - 14, ep_t, 0.95, facing=1, walking=True, holding_tablet=True)
            draw_taxue_robot(d, 640 + frac * 160, gy - 6, ep_t, "slush_walk", 1.0, facing=1, hud_color=hud_col)
        elif beat_idx == 1:
            draw_zhou(d, 460, gy - 12, ep_t, 0.98, facing=1, kneeling=True)
            draw_xiaolan(d, 595, gy - 12, ep_t, 0.96, facing=1, kneeling=True, holding_tablet=True)
            draw_taxue_robot(d, 790, gy - 6, ep_t, "scan_ahead", 1.0, facing=1, hud_color=hud_col)
        else:
            draw_xiaolan(d, 490, gy - 14, ep_t, 0.98, facing=1, holding_tablet=True)
            draw_zhou(d, 370, gy - 16, ep_t, 1.0, facing=1)
            draw_taxue_robot(d, 740, gy - 10, ep_t, "learn_pulse", 1.02, facing=-1, hud_color=hud_col)
    elif ep_num == 9:
        if beat_idx == 0:
            draw_taxue_robot(d, 360 + frac * 380, gy - 26, ep_t, "flood_patrol", 1.06, facing=1, hud_color=hud_col)
        elif beat_idx == 1:
            draw_zhou(d, 280, gy - 26, ep_t, 0.96, facing=1, flashlight=True)
            draw_xiaolan(d, 405, gy - 24, ep_t, 0.95, facing=1, holding_tablet=True)
            draw_taxue_robot(d, 675, gy - 22, ep_t, "warn_stop", 1.04, facing=1, hud_color=hud_col)
        else:
            draw_taxue_robot(d, 480, gy - 24, ep_t, "guide_beam", 1.02, facing=1, hud_color=hud_col)
            draw_zhou(d, 780, gy - 26, ep_t, 0.98, facing=1, flashlight=True)
            draw_xiaolan(d, 665, gy - 24, ep_t, 0.96, facing=1, holding_tablet=True)
    elif ep_num == 10:
        if beat_idx == 0:
            dx = frac * 220
            draw_zhou(d, 300 + dx, gy - 8, ep_t, 0.98, facing=1, walking=True)
            draw_xiaolan(d, 430 + dx, gy - 6, ep_t, 0.96, facing=1, walking=True, holding_tablet=False)
            draw_taxue_robot(d, 595 + dx, gy - 2, ep_t, "walk_normal", 0.98, facing=1, hud_color=hud_col)
        elif beat_idx == 1:
            draw_zhou(d, 440, gy - 8, ep_t, 1.0, facing=1)
            draw_xiaolan(d, 580, gy - 6, ep_t, 0.98, facing=1, holding_tablet=True)
            draw_taxue_robot(d, 760, gy - 2, ep_t, "idle_curious", 1.0, facing=-1, hud_color=hud_col)
        else:
            # Iconic closing horizon trio standing side by side facing golden sunrise
            draw_zhou(d, 470, gy - 10, ep_t, 1.02, facing=1)
            draw_xiaolan(d, 595, gy - 8, ep_t, 1.0, facing=1, holding_tablet=False)
            draw_taxue_robot(d, 745, gy - 4, ep_t, "stand_horizon", 1.02, facing=1, hud_color=hud_col)

    # Weather particles & lighting over characters
    draw_weather_particles(d, ep["weather"], ep_t, seed=ep["num"] * 31 + beat_idx)

    # Paste cached top-left watermark, top-right semantic HUD, and bottom subtitle
    frame.paste(wm_patch, (24, 20), wm_patch)
    frame.paste(hud_patch, (W - 352, 20), hud_patch)
    if sub_patch is not None:
        frame.paste(sub_patch, (80, H - 96), sub_patch)

    # Smooth fade in after title card & dip to black at end of episode
    fade = 1.0
    if ep_t < 6.8:
        fade = max(0.0, (ep_t - 6.0) / 0.8)
    elif ep_t > FILM_META["episode_sec"] - FILM_META["fade_out_sec"]:
        fade = max(0.0, (FILM_META["episode_sec"] - ep_t) / FILM_META["fade_out_sec"])
    return apply_fade(frame, fade)


def render_credits_frame(t: float, layers: Dict[str, Image.Image]) -> Image.Image:
    """19:35 - 20:00 (25s) End credits + transparent AI disclosure & originality statement."""
    pan = int(t * 3.5)
    frame = layers["sky"].crop((pan, 0, pan + W, H)).copy()
    far_c = layers["far"].crop((int(pan * 0.4), 0, int(pan * 0.4) + W, H))
    frame.paste(far_c, (0, 0), far_c)

    d = ImageDraw.Draw(frame, "RGBA")
    d.rectangle([0, 0, W, H], fill=(8, 12, 22, 205))
    draw_weather_particles(d, "golden_motes", t, seed=88)

    f_h = get_font(FONT_SERIF_BOLD, 38)
    f_sub = get_font(FONT_SANS_BOLD, 24)
    f_body = get_font(FONT_SANS_REG, 21)
    f_small = get_font(FONT_SANS_REG, 18)

    def center_text(y: int, txt: str, font: ImageFont.FreeTypeFont, color: Tuple[int, int, int, int]) -> None:
        bb = d.textbbox((0, 0), txt, font=font)
        d.text(((W - (bb[2] - bb[0])) // 2, y), txt, font=font, fill=color)

    if t < 8.5:
        a = int(255 * min(1.0, t / 1.0) * min(1.0, (8.5 - t) / 1.0))
        center_text(135, "《守山人的第二双眼睛》", f_h, (250, 252, 255, a))
        center_text(196, "“科技从不取代守山人，只是成为他们信赖的第二双眼睛。”", f_sub, (255, 220, 138, a))
        d.line([(W // 2 - 220, 246), (W // 2 + 220, 246)], fill=(120, 226, 244, int(a * 0.8)), width=2)
        center_text(274, "虚构角色表", f_sub, (124, 228, 248, a))
        roster = [
            "小岚 —— 哈尔滨高校机器人研究生 / 返乡智慧巡护研发者",
            "踏雪 —— 四足语义地形风险感知巡护机器人",
            "周师傅 —— 北岭护林站三十年老护林员",
            "阿凯 —— 暴雪夜受困徒步者",
            "（本片全部人物与机构均为虚构创作，无真实人物肖像，无商业广告植入）",
        ]
        for idx, line in enumerate(roster):
            col = (182, 200, 220, a) if idx == 4 else (234, 242, 252, a)
            center_text(324 + idx * 42, line, f_small if idx == 4 else f_body, col)

    elif t < 18.5:
        lt = t - 8.5
        a = int(255 * min(1.0, lt / 1.0) * min(1.0, (10.0 - lt) / 1.0))
        center_text(108, "AI 创作工具与原创透明声明", f_h, (108, 232, 250, a))
        d.line([(W // 2 - 260, 166), (W // 2 + 260, 166)], fill=(108, 232, 250, int(a * 0.8)), width=2)
        notes = [
            "剧本与叙事策划：创作者设定框架并结合大语言模型 AI 辅助起草与校对",
            "视觉画面与动画：本地 Python + Pillow + NumPy 程序化分层插画渲染",
            "音乐与环境音效：本地 Python + NumPy + SciPy 五声音阶算法原创合成",
            "字幕与成片封装：Noto CJK SC 开源字体烧录 · FFmpeg H.264 / AAC 封装",
            "素材与广告声明：全程未使用第三方版权图片/视频/音频素材，无商业广告植入",
            "平台额度声明：未使用飞兔兔平台免费算力/Token额度（按规则版权归创作者所有）",
        ]
        for idx, line in enumerate(notes):
            col = (255, 218, 134, a) if idx >= 4 else (236, 244, 252, a)
            center_text(204 + idx * 52, line, f_body, col)
    else:
        lt = t - 18.5
        a = int(255 * min(1.0, lt / 1.0) * min(1.0, (6.5 - lt) / 1.5))
        center_text(230, FILM_META["event_name"], f_sub, (240, 248, 255, a))
        center_text(280, FILM_META["unit_name"], f_sub, (255, 216, 130, a))
        d.line([(W // 2 - 200, 336), (W // 2 + 200, 336)], fill=(108, 232, 250, int(a * 0.8)), width=2)
        center_text(364, "感谢每一位风雪中的守山人", f_h, (248, 252, 255, a))
        center_text(432, "— 剧终 —", f_sub, (186, 206, 228, a))

    fade = 1.0
    if t < 1.0:
        fade = t / 1.0
    elif t > 23.2:
        fade = max(0.0, (25.0 - t) / 1.8)
    return apply_fade(frame, fade)


def encode_pipe_cmd(out_mp4: str, crf: int = 23) -> List[str]:
    return [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(RENDER_FPS), "-i", "-",
        "-r", str(OUT_FPS),
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ]


def render_segment_worker(task: Tuple[str, int, str]) -> Tuple[str, float, int]:
    """Worker process: renders opening, one episode, or credits directly into an H.264 segment MP4."""
    kind, idx, out_mp4 = task
    t0 = time.time()
    proc = subprocess.Popen(encode_pipe_cmd(out_mp4), stdin=subprocess.PIPE)
    assert proc.stdin is not None
    frames_written = 0

    try:
        if kind == "opening":
            layers = build_scene_layers("snow_station", "harbin_night", seed=101)
            n_frames = FILM_META["opening_sec"] * RENDER_FPS
            for f in range(n_frames):
                img = render_opening_frame(f / RENDER_FPS, layers)
                proc.stdin.write(img.tobytes())
                frames_written += 1

        elif kind == "episode":
            ep = EPISODES[idx]
            layers = build_scene_layers(ep["scene_type"], ep["palette"], seed=300 + ep["num"] * 13)
            # Pre-cache HUD patches for the 3 beats
            hud_patches = [render_hud_patch(ep["cn_num"], ep["title"], b["hud"]) for b in ep["beats"]]
            # Pre-cache subtitle patches for the 15 lines
            sub_entries = [(t0_l, t1_l, render_subtitle_patch(spk, txt)) for (t0_l, t1_l, spk, txt) in ep["lines"]]

            n_frames = FILM_META["episode_sec"] * RENDER_FPS
            tc_sec = FILM_META["title_card_sec"]
            for f in range(n_frames):
                ep_t = f / RENDER_FPS
                if ep_t < tc_sec:
                    img = render_chapter_card(ep, ep_t, layers)
                else:
                    story_t = ep_t - tc_sec
                    beat_idx = min(2, int(story_t // 36.0))
                    beat_t = story_t - beat_idx * 36.0
                    active_sub = None
                    for st0, st1, spatch in sub_entries:
                        if st0 <= ep_t <= st1:
                            active_sub = spatch
                            break
                    wm, hp = hud_patches[beat_idx]
                    img = render_story_frame(ep, beat_idx, beat_t, ep_t, layers, wm, hp, active_sub)
                proc.stdin.write(img.tobytes())
                frames_written += 1

        elif kind == "credits":
            layers = build_scene_layers("sunrise_forest", "golden_sunrise", seed=909)
            n_frames = FILM_META["credits_sec"] * RENDER_FPS
            for f in range(n_frames):
                img = render_credits_frame(f / RENDER_FPS, layers)
                proc.stdin.write(img.tobytes())
                frames_written += 1
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed on {kind}:{idx} with code {ret}")

    elapsed = time.time() - t0
    return (os.path.basename(out_mp4), elapsed, frames_written)


def run_benchmark(out_dir: str) -> None:
    """Measure small batch render speed & export visual preview stills before full 20-min render."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    ep = EPISODES[4]  # Ep 5: Snowy ridge cautious walk
    layers = build_scene_layers(ep["scene_type"], ep["palette"], seed=300 + ep["num"] * 13)
    t_bg = time.time() - t0

    hud_patches = [render_hud_patch(ep["cn_num"], ep["title"], b["hud"]) for b in ep["beats"]]
    sub_patch = render_subtitle_patch(ep["lines"][6][2], ep["lines"][6][3])

    bench_mp4 = os.path.join(out_dir, "_bench_5s.mp4")
    t_r0 = time.time()
    proc = subprocess.Popen(encode_pipe_cmd(bench_mp4), stdin=subprocess.PIPE)
    assert proc.stdin is not None
    n_frames = 5 * RENDER_FPS  # 60 unique frames = 5s
    for f in range(n_frames):
        ep_t = 44.0 + f / RENDER_FPS
        wm, hp = hud_patches[1]
        img = render_story_frame(ep, 1, ep_t - 42.0, ep_t, layers, wm, hp, sub_patch)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    t_render = time.time() - t_r0

    fps_eff = n_frames / t_render
    total_frames = FILM_META["total_sec"] * RENDER_FPS
    est_single_sec = total_frames / fps_eff
    est_4core_sec = est_single_sec / 3.4  # conservative parallel scaling factor

    print(f"Benchmark: bg_build={t_bg:.2f}s, {n_frames} frames encoded in {t_render:.2f}s ({fps_eff:.1f} render fps)")
    print(f"Extrapolated 20-min ({total_frames} unique frames): single-core ~{est_single_sec/60:.1f} min, 4-core ~{est_4core_sec/60:.1f} min")

    # Save visual inspection frames across diverse episodes
    open_layers = build_scene_layers("snow_station", "harbin_night", seed=101)
    render_opening_frame(7.5, open_layers).save(os.path.join(out_dir, "_preview_opening.png"))
    for ep_i, b_i, line_i, name in [
        (0, 1, 6, "_preview_ep1.png"),
        (4, 1, 6, "_preview_ep5.png"),
        (6, 1, 7, "_preview_ep7.png"),
        (9, 2, 12, "_preview_ep10.png"),
    ]:
        e = EPISODES[ep_i]
        ls = build_scene_layers(e["scene_type"], e["palette"], seed=300 + e["num"] * 13)
        wm, hp = render_hud_patch(e["cn_num"], e["title"], e["beats"][b_i]["hud"])
        sp = render_subtitle_patch(e["lines"][line_i][2], e["lines"][line_i][3])
        render_story_frame(e, b_i, 16.0, 6.0 + b_i * 36.0 + 16.0, ls, wm, hp, sp).save(os.path.join(out_dir, name))
    cred_layers = build_scene_layers("sunrise_forest", "golden_sunrise", seed=909)
    render_credits_frame(13.0, cred_layers).save(os.path.join(out_dir, "_preview_credits.png"))
    print("Saved preview PNGs in", out_dir)


def render_poster(out_png: str) -> None:
    """Render clean 1280x720 key-visual poster matching the film's art style."""
    layers = build_scene_layers("sunrise_forest", "golden_sunrise", seed=909)
    frame = layers["sky"].crop((120, 0, 120 + W, H)).copy()
    frame.paste(layers["far"].crop((70, 0, 70 + W, H)), (0, 0), layers["far"].crop((70, 0, 70 + W, H)))
    frame.paste(layers["mid"].crop((100, 0, 100 + W, H)), (0, 0), layers["mid"].crop((100, 0, 100 + W, H)))
    frame.paste(layers["fg"].crop((120, 0, 120 + W, H)), (0, 0), layers["fg"].crop((120, 0, 120 + W, H)))

    # Smooth non-banded left-side cinematic vignette via NumPy alpha ramp
    arr = np.array(frame, dtype=np.float32)
    x_ramp = np.clip(1.0 - np.arange(W, dtype=np.float32) / 720.0, 0.0, 1.0) ** 1.25
    vig_a = (0.72 * x_ramp)[None, :, None]
    tint = np.array([10.0, 18.0, 32.0], dtype=np.float32)[None, None, :]
    frame = Image.fromarray(np.clip(arr * (1.0 - vig_a) + tint * vig_a, 0, 255).astype(np.uint8), mode="RGB")

    d = ImageDraw.Draw(frame, "RGBA")
    draw_zhou(d, 740, 582, 2.0, 1.15, facing=1)
    draw_xiaolan(d, 875, 586, 2.0, 1.12, facing=1, holding_tablet=True)
    draw_taxue_robot(d, 1035, 594, 2.0, "guide_beam", 1.18, facing=1, hud_color=(96, 238, 152))
    draw_weather_particles(d, "golden_motes", 4.0, seed=55)

    f_ev = get_font(FONT_SANS_BOLD, 20)
    f_unit = get_font(FONT_SANS_BOLD, 22)
    f_tit = get_font(FONT_SERIF_BOLD, 62)
    f_sub = get_font(FONT_SANS_REG, 24)
    f_meta = get_font(FONT_SANS_REG, 18)

    eb = d.textbbox((0, 0), FILM_META["event_name"], font=f_ev)
    ew = eb[2] - eb[0]
    rrect(d, [54, 62, 54 + ew + 40, 104], radius=18, fill=(14, 28, 50, 215), outline=(104, 226, 248, 220), width=2)
    d.text((74, 70), FILM_META["event_name"], font=f_ev, fill=(238, 248, 255, 255))
    d.text((58, 120), FILM_META["unit_name"], font=f_unit, fill=(255, 214, 126, 255))

    d.text((54, 186), "守山人的", font=f_tit, fill=(250, 253, 255, 255))
    d.text((54, 264), "第二双眼睛", font=f_tit, fill=(255, 224, 144, 255))
    d.line([(58, 356), (480, 356)], fill=(104, 226, 248, 230), width=3)
    d.text((58, 376), FILM_META["tagline"], font=f_sub, fill=(228, 238, 248, 250))
    d.text((58, 422), "全十集连续AI短剧 · 约20分钟 · 16:9 简体中文字幕", font=f_meta, fill=(192, 212, 232, 235))
    d.text((58, 650), "原创程序化分层动画 · 五声音阶原创合成配乐 · 无商业广告植入", font=f_meta, fill=(214, 228, 242, 220))

    frame.save(out_png)
    print(f"Rendered poster: {out_png}")


def _segment_duration(path: str) -> float:
    if not os.path.isfile(path) or os.path.getsize(path) < 1024:
        return -1.0
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            text=True,
        ).strip()
        return float(out)
    except Exception:
        return -1.0


def build_full_film(work_dir: str, workers: int = 4) -> None:
    t_all = time.time()
    seg_dir = os.path.join(work_dir, "_segments")
    os.makedirs(seg_dir, exist_ok=True)

    bgm_wav = os.path.join(work_dir, "bgm_original.wav")
    if not os.path.exists(bgm_wav):
        from synth_bgm import generate_full_bgm
        generate_full_bgm(bgm_wav)

    all_tasks: List[Tuple[str, int, str, float]] = [
        ("opening", 0, os.path.join(seg_dir, "seg_00_opening.mp4"), float(FILM_META["opening_sec"]))
    ]
    for i in range(len(EPISODES)):
        all_tasks.append(
            ("episode", i, os.path.join(seg_dir, f"seg_{i+1:02d}_ep{i+1:02d}.mp4"), float(FILM_META["episode_sec"]))
        )
    all_tasks.append(("credits", 0, os.path.join(seg_dir, "seg_11_credits.mp4"), float(FILM_META["credits_sec"])))

    pending_tasks: List[Tuple[str, int, str]] = []
    for kind, idx, path, exp_dur in all_tasks:
        dur = _segment_duration(path)
        if abs(dur - exp_dur) < 0.2:
            print(f"  reuse valid {os.path.basename(path)} ({dur:.2f}s)")
        else:
            pending_tasks.append((kind, idx, path))

    if pending_tasks:
        print(f"Rendering {len(pending_tasks)} pending segment(s) across {min(workers, len(pending_tasks))} worker(s)...")
        with Pool(processes=min(workers, len(pending_tasks))) as pool:
            results = pool.map(render_segment_worker, pending_tasks)
        for name, sec, nf in results:
            print(f"  done {name}: {nf} frames in {sec:.1f}s")

    concat_txt = os.path.join(seg_dir, "concat.txt")
    with open(concat_txt, "w", encoding="utf-8") as cf:
        for _, _, path, _ in all_tasks:
            cf.write(f"file '{path}'\n")

    final_mp4 = os.path.join(work_dir, f"{FILM_META['title']}.mp4")
    mux_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-i", bgm_wav,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-ar", "44100",
        "-shortest", "-movflags", "+faststart",
        final_mp4,
    ]
    subprocess.run(mux_cmd, check=True)

    # Render poster + extract 3 representative sample stills directly from final MP4
    render_poster(os.path.join(work_dir, "poster.png"))
    sample_times = [
        ("sample1.png", "00:05:10"),  # Ep 3 black ice / frozen river
        ("sample2.png", "00:09:15"),  # Ep 5 cautious slow-down on snow ridge
        ("sample3.png", "00:13:05"),  # Ep 7 blizzard ravine rescue
    ]
    for fname, ts in sample_times:
        out_img = os.path.join(work_dir, fname)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", ts, "-i", final_mp4, "-frames:v", "1", out_img],
            check=True,
        )

    # Clean up temporary intermediate segments & raw wav (keep compact repo; wav can be regenerated anytime)
    shutil.rmtree(seg_dir, ignore_errors=True)
    if os.path.exists(bgm_wav):
        os.remove(bgm_wav)

    size_mb = os.path.getsize(final_mp4) / (1024 * 1024)
    print(f"SUCCESS: {final_mp4} ({size_mb:.2f} MB) built in {(time.time() - t_all)/60:.2f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 《守山人的第二双眼睛》")
    parser.add_argument("--benchmark", action="store_true", help="Run 5s benchmark & render preview frames")
    parser.add_argument("--full", action="store_true", help="Render full 20-minute film MP4 + stills")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.benchmark:
        run_benchmark(os.path.join(here, "_bench"))
    elif args.full:
        build_full_film(here, workers=args.workers)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
