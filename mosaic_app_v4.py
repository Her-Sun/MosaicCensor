#!/usr/bin/env python3
"""Local-only mosaic app (requirements v4). PySide6 + Pillow + numpy.
Images never leave the PC. Run: python mosaic_app_v4.py [image.png]
"""
import math, os, queue, re, sys, tempfile, threading
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
from PySide6.QtCore import Qt, QPointF, QRectF, Signal, QObject
from PySide6.QtGui import QAction, QColor, QCursor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog,
                               QLabel, QMainWindow, QMessageBox, QSpinBox, QVBoxLayout, QWidget)

HANDLE = 12          # px on screen (selection handles / polygon vertex marks)
ROT_DIST = 42        # px on screen above top edge
UNDO_MAX = 10

def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', p.name)]

def rasterize(shape, w, h):
    """shape dict -> bool mask (h,w)."""
    mask = np.zeros((h, w), bool)
    if shape['kind'] in ('rect', 'ellipse'):
        cx, cy, hw, hh, ang = shape['cx'], shape['cy'], shape['hw'], shape['hh'], shape['ang']
        r = math.hypot(hw, hh) + 2
        x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
        if x1 <= x0 or y1 <= y0: return mask
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx, dy = xs + .5 - cx, ys + .5 - cy
        c, s = math.cos(-ang), math.sin(-ang)
        lx, ly = dx * c - dy * s, dx * s + dy * c
        if shape['kind'] == 'rect':
            inside = (np.abs(lx) <= hw) & (np.abs(ly) <= hh)
        else:
            inside = (lx / max(hw, .5)) ** 2 + (ly / max(hh, .5)) ** 2 <= 1
        mask[y0:y1, x0:x1] = inside
    elif shape['kind'] == 'polygon' and len(shape['pts']) >= 3:
        pts = shape['pts']  # even-odd scanline
        ys = [p[1] for p in pts]
        for y in range(max(0, int(min(ys))), min(h, int(max(ys)) + 1)):
            yc, nodes = y + .5, []
            for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
                if (ay <= yc < by) or (by <= yc < ay):
                    nodes.append(ax + (yc - ay) / (by - ay) * (bx - ax))
            nodes.sort()
            for a, b in zip(nodes[::2], nodes[1::2]):
                lo, hi = max(0, math.ceil(a - .5)), min(w, math.ceil(b - .5))
                if hi > lo: mask[y, lo:hi] = True
    return mask

def fuzzy_mask(img, sx, sy, thr):
    """8-neighbour flood fill; Euclidean RGBA distance to seed colour <= thr."""
    h, w = img.shape[:2]
    seed = img[sy, sx].astype(np.int32)
    d = img.astype(np.int32) - seed
    cand = (d * d).sum(2) <= thr * thr
    out = np.zeros((h, w), bool)
    if not cand[sy, sx]: return out
    dq = deque([(sx, sy)]); out[sy, sx] = True
    while dq:
        x, y = dq.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and cand[ny, nx] and not out[ny, nx]:
                    out[ny, nx] = True; dq.append((nx, ny))
    return out

def apply_mosaic(img, mask, size):
    """Block colour = average colour of the pixels inside the selection
    within the block (pixels outside the selection do not contribute).
    Origin = selection bbox top-left (image origin when no selection).
    Only pixels inside the selection are replaced, so the mosaic never
    spills outside it; a boundary block is clipped to the selection shape."""
    out = img.copy(); h, w = img.shape[:2]
    if mask is None or not mask.any():
        mask = np.ones((h, w), bool); ox = oy = 0
    else:
        ys, xs = np.nonzero(mask); ox, oy = int(xs.min()), int(ys.min())
    for by in range(oy, h, size):
        for bx in range(ox, w, size):
            blk = mask[by:by + size, bx:bx + size]
            if blk.any():
                region = img[by:by + size, bx:bx + size]
                avg = np.rint(region[blk].mean(axis=0))
                out[by:by + size, bx:bx + size][blk] = avg.astype(img.dtype)
    return out

class SaveWorker(QObject):
    done = Signal(str, bool, str)
    def __init__(self):
        super().__init__(); self.q = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()
    def submit(self, arr, info, dest): self.q.put((arr, info, dest))
    def _run(self):
        while True:
            item = self.q.get()
            if item is None: self.q.task_done(); return
            arr, info, dest = item
            try:
                save_png(arr, info, dest); self.done.emit(str(dest), True, '')
            except Exception as e:
                print(f'保存失敗: {dest}: {e}', file=sys.stderr)
                self.done.emit(str(dest), False, str(e))
            self.q.task_done()
    def wait_idle(self): self.q.join()

def save_png(arr, info, dest: Path):
    im = Image.fromarray(arr, 'RGBA')
    pnginfo = PngImagePlugin.PngInfo()
    kwargs = {}
    for k, v in info.items():
        if k in ('icc_profile', 'exif', 'dpi'):
            kwargs[k] = v
        elif isinstance(v, str):
            pnginfo.add_text(k, v)
        elif isinstance(v, bytes):
            try: pnginfo.add_text(k, v.decode('utf-8'))
            except UnicodeDecodeError: pnginfo.add_itxt(k, v.decode('utf-8', 'replace'))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), suffix='.tmp.png'); os.close(fd)
    try:
        im.save(tmp, pnginfo=pnginfo, compress_level=9, **kwargs); os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp): os.unlink(tmp)
        raise

class Canvas(QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win
        self.setMouseTracking(True); self.setFocusPolicy(Qt.StrongFocus)
        self.scale = 1.0; self.off = QPointF(0, 0)
        self._pan_start = None; self._pan_off = None; self._last_pos = None
    def to_img(self, p): return ((p.x() - self.off.x()) / self.scale, (p.y() - self.off.y()) / self.scale)
    def to_scr(self, x, y): return QPointF(x * self.scale + self.off.x(), y * self.scale + self.off.y())
    def fit(self):
        w = self.win
        if w.img is None: return
        ih, iw = w.img.shape[:2]
        self.scale = max(.01, min(self.width() / iw, self.height() / ih) * 0.8)
        self.off = QPointF((self.width() - iw * self.scale) / 2, (self.height() - ih * self.scale) / 2)
        self.update()
    def paintEvent(self, _):
        w = self.win; p = QPainter(self)
        p.fillRect(self.rect(), QColor(60, 60, 60))
        if w.img is None:
            p.setPen(Qt.white); p.setFont(QFont('', 16))
            p.drawText(self.rect(), Qt.AlignCenter, 'PNGを引数で渡すか、ファイルを開いてください'); return
        arr = w.preview if w.preview is not None else w.img
        ih, iw = arr.shape[:2]
        q = QImage(arr.data, iw, ih, iw * 4, QImage.Format_RGBA8888)
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        p.drawImage(QRectF(self.off.x(), self.off.y(), iw * self.scale, ih * self.scale), q)
        if w.overlay is not None:
            p.drawImage(QRectF(self.off.x(), self.off.y(), iw * self.scale, ih * self.scale), w.overlay)
        w.draw_editing(p, self)
    def wheelEvent(self, e):
        mods = e.modifiers(); d = e.angleDelta().y()
        if mods & Qt.ControlModifier:
            f = 1.1 if d > 0 else 1 / 1.1
            ns = min(8.0, max(.1, self.scale * f)); f = ns / self.scale
            pos = e.position(); self.off = pos - (pos - self.off) * f; self.scale = ns
        elif mods & Qt.ShiftModifier:
            self.off.setX(self.off.x() + d / 2)
        else:
            self.off.setY(self.off.y() + d / 2)
        self.update()
    def begin_space_pan(self):
        # Grab at the current mouse position; no mouse button needed.
        pos = self._last_pos
        if pos is None:
            pos = QPointF(self.mapFromGlobal(QCursor.pos()))
        self._pan_start = QPointF(pos); self._pan_off = QPointF(self.off)
        self.setCursor(Qt.ClosedHandCursor)
    def end_space_pan(self):
        self._pan_start = None; self._pan_off = None
        self.setCursor(Qt.ArrowCursor)
    def mousePressEvent(self, e):
        self._last_pos = e.position()
        if self.win.space_down:
            return  # panning by mouse movement alone; ignore clicks
        self.win.press(self.to_img(e.position()), e)
    def mouseMoveEvent(self, e):
        self._last_pos = e.position()
        if self._pan_start is not None:
            self.off = self._pan_off + (e.position() - self._pan_start)
            self.update(); return
        self.win.move(self.to_img(e.position()), e)
    def mouseReleaseEvent(self, e):
        self._last_pos = e.position()
        if self.win.space_down:
            return  # pan ends only when Space is released
        self.win.release(self.to_img(e.position()), e)
    def mouseDoubleClickEvent(self, e):
        if self.win.space_down: return
        self.win.double(self.to_img(e.position()), e)

class Main(QMainWindow):
    def __init__(self, start: Path | None):
        super().__init__(); self.setWindowTitle('ローカル・モザイク')
        self.resize(1200, 900)
        self.canvas = Canvas(self); self.setCentralWidget(self.canvas)
        self.img = None; self.info = {}; self.mask = None; self.preview = None
        self.overlay = None; self.editing = None; self.edit_mode = 'replace'
        self.tool = 'rect'; self.mosaic_size = 10; self.mosaic_used = False
        self.threshold = 20
        self.undo_stack = []; self.redo_stack = []
        self.drag = None; self.poly_pts = None; self.poly_mode = 'add'
        self.space_down = False
        self.files = []; self.index = -1
        self.saver = SaveWorker(); self.saver.done.connect(self.on_saved)
        self._menus(); self._shortcuts()
        if start is not None:
            folder = start if start.is_dir() else start.parent
            self.files = sorted([f for f in folder.iterdir()
                                 if f.suffix.lower() == '.png' and not f.name.startswith('M_')],
                                key=natural_key)
            if self.files: self.load(self._index_of(start))
            else: self.statusBar().showMessage('対象PNGがありません（M_付きは除外）')
        self.statusBar().setFont(QFont('', 13))

    # ---------- setup ----------
    def _menus(self):
        m = self.menuBar(); m.setFont(QFont('', 13))
        fm = m.addMenu('ファイル')
        for label, fn in [('開く', self.open_dialog), ('上書き保存', self.save_overwrite),
                          ('隣の_Mフォルダへ保存', self.save_m),
                          ('名前を付けて保存', self.save_as), ('次の画像 V', lambda: self.move_img(1)),
                          ('前の画像 C', lambda: self.move_img(-1))]:
            a = QAction(label, self); a.triggered.connect(fn); fm.addAction(a)
        tm = m.addMenu('ツール')
        for label, t in [('矩形選択 R', 'rect'), ('楕円選択 E', 'ellipse'),
                         ('多角形選択 F', 'polygon'), ('ファジー選択 G', 'fuzzy')]:
            a = QAction(label, self); a.triggered.connect(lambda _, t=t: self.set_tool(t)); tm.addAction(a)
        mm = m.addMenu('モザイク')
        for label, fn in [('モザイク（ダイアログ）', self.mosaic_dialog), ('繰り返し', self.mosaic_repeat)]:
            a = QAction(label, self); a.triggered.connect(fn); mm.addAction(a)
        em = m.addMenu('編集')
        for label, fn in [('Undo', self.undo), ('Redo', self.redo),
                          ('全選択', self.select_all), ('選択解除', self.select_none)]:
            a = QAction(label, self); a.triggered.connect(fn); em.addAction(a)

    def _shortcuts(self):
        binds = [('Ctrl+F', self.mosaic_repeat), ('Ctrl+Shift+F', self.mosaic_dialog),
                 ('Ctrl+S', self.save_overwrite), ('Ctrl+E', self.save_m),
                 ('Ctrl+Shift+S', self.save_as),
                 ('Ctrl+Right', lambda: self.move_img(1)), ('Ctrl+Left', lambda: self.move_img(-1)),
                 ('V', lambda: self.move_img(1)), ('C', lambda: self.move_img(-1)),
                 ('Ctrl+Z', self.undo), ('Ctrl+Y', self.redo),
                 ('Ctrl+A', self.select_all), ('Ctrl+D', self.select_none),
                 ('Home', self.canvas.fit), ('Return', self.confirm_editing),
                 ('Escape', self.cancel), ('Backspace', self.poly_back)]
        for key, fn in binds:
            QShortcut(QKeySequence(key), self, activated=fn)
        for key, t in [('R', 'rect'), ('E', 'ellipse'), ('F', 'polygon'), ('G', 'fuzzy')]:
            QShortcut(QKeySequence(key), self, activated=lambda t=t: self.set_tool(t))

    # ---------- image / files ----------
    def _index_of(self, path):
        """Index of path in self.files (list order unchanged); 0 if absent
        (e.g. an M_-prefixed argument, which is excluded from the list)."""
        if path is None or path.is_dir(): return 0
        target = os.path.normcase(str(path.resolve()))
        for i, f in enumerate(self.files):
            if os.path.normcase(str(f.resolve())) == target: return i
        return 0
    def size_label(self):
        h, w = self.img.shape[:2]
        return f'{w}×{h}px'
    def load(self, idx):
        self.index = idx; path = self.files[idx]
        note = ''
        with Image.open(path) as im:
            self.info = dict(im.info)
            if getattr(im, 'is_animated', False):
                note = '  アニメーションPNG: 1コマ目のみ対象'
            self.img = np.array(im.convert('RGBA'))
        self.mask = np.zeros(self.img.shape[:2], bool)
        self.editing = None; self.poly_pts = None; self.preview = None
        self.undo_stack.clear(); self.redo_stack.clear()
        self.refresh_overlay(); self.canvas.fit()
        self.statusBar().showMessage(f'{idx + 1}/{len(self.files)}  {path.name}  {self.size_label()}  ツール:{self.tool}{note}')
    def move_img(self, d):
        if not self.files: return
        n = self.index + d
        if n < 0: QMessageBox.information(self, '', '最初の画像です'); return
        if n >= len(self.files): QMessageBox.information(self, '', '最後の画像です'); return
        self.load(n)
    def open_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, 'PNGを開く', '', 'PNG (*.png *.PNG)')
        if f:
            p = Path(f)
            self.files = sorted([x for x in p.parent.iterdir()
                                 if x.suffix.lower() == '.png' and not x.name.startswith('M_')],
                                key=natural_key)
            if self.files: self.load(self._index_of(p))

    # ---------- undo ----------
    def push_undo(self):
        self.undo_stack.append((self.img.copy(), self.mask.copy()))
        if len(self.undo_stack) > UNDO_MAX: self.undo_stack.pop(0)
        self.redo_stack.clear()
    def undo(self):
        if not self.undo_stack: return
        self.redo_stack.append((self.img.copy(), self.mask.copy()))
        self.img, self.mask = self.undo_stack.pop(); self.editing = None
        self.refresh_overlay(); self.canvas.update()
    def redo(self):
        if not self.redo_stack: return
        self.undo_stack.append((self.img.copy(), self.mask.copy()))
        self.img, self.mask = self.redo_stack.pop(); self.editing = None
        self.refresh_overlay(); self.canvas.update()

    # ---------- selection ----------
    def set_tool(self, t):
        self.confirm_editing(); self.tool = t
        self.statusBar().showMessage(f'ツール:{t}')
    def combine(self, base, new, mode):
        if mode == 'add': return base | new
        if mode == 'subtract': return base & ~new
        return new
    def confirm_editing(self):
        if self.editing is None or self.img is None: return
        h, w = self.img.shape[:2]
        new = rasterize(self.editing, w, h)
        self.push_undo(); self.mask = self.combine(self.mask, new, self.edit_mode)
        self.editing = None; self.refresh_overlay(); self.canvas.update()
    def select_all(self):
        if self.img is None: return
        self.push_undo(); self.mask[:] = True; self.refresh_overlay(); self.canvas.update()
    def select_none(self):
        if self.img is None: return
        self.push_undo(); self.mask[:] = False; self.editing = None
        self.refresh_overlay(); self.canvas.update()
    def cancel(self):
        self.poly_pts = None; self.editing = None; self.drag = None
        self.refresh_overlay(); self.canvas.update()
    def poly_back(self):
        if self.poly_pts: self.poly_pts.pop(); self.canvas.update()
    def refresh_overlay(self):
        if self.img is None: self.overlay = None; return
        m = self.mask
        edge = m & ~np.roll(m, 1, 0) | m & ~np.roll(m, -1, 0) | m & ~np.roll(m, 1, 1) | m & ~np.roll(m, -1, 1)
        h, w = m.shape; ov = np.zeros((h, w, 4), np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        white = edge & (((xx + yy) // 4) % 2 == 0); black = edge & ~white
        ov[white] = (255, 255, 255, 255); ov[black] = (0, 0, 0, 255)
        self._ov_arr = np.ascontiguousarray(ov)
        self.overlay = QImage(self._ov_arr.data, w, h, w * 4, QImage.Format_RGBA8888)

    def handles(self, s):
        """screen-space handle positions: dict name->(img x,y)"""
        c, sn = math.cos(s['ang']), math.sin(s['ang'])
        pts = {}
        for name, (lx, ly) in {'nw': (-s['hw'], -s['hh']), 'n': (0, -s['hh']), 'ne': (s['hw'], -s['hh']),
                               'e': (s['hw'], 0), 'se': (s['hw'], s['hh']), 's': (0, s['hh']),
                               'sw': (-s['hw'], s['hh']), 'w': (-s['hw'], 0)}.items():
            pts[name] = (s['cx'] + lx * c - ly * sn, s['cy'] + lx * sn + ly * c)
        d = s['hh'] + ROT_DIST / self.canvas.scale
        pts['rot'] = (s['cx'] + d * sn, s['cy'] - d * c)
        return pts

    def outline_dist(self, s, x, y):
        """Image-coordinate distance from (x, y) to a rect/ellipse outline."""
        c, sn = math.cos(-s['ang']), math.sin(-s['ang'])
        dx, dy = x - s['cx'], y - s['cy']
        lx, ly = dx * c - dy * sn, dx * sn + dy * c
        if s['kind'] == 'rect':
            ex, ey = abs(lx) - s['hw'], abs(ly) - s['hh']
            if ex <= 0 and ey <= 0:
                return min(-ex, -ey)
            return math.hypot(max(ex, 0), max(ey, 0))
        # ellipse: nearest sampled point on the perimeter (press-time only)
        t = np.linspace(0, 2 * math.pi, 180, endpoint=False)
        px, py = s['hw'] * np.cos(t), s['hh'] * np.sin(t)
        return float(np.hypot(px - lx, py - ly).min())

    def draw_editing(self, p, cv):
        pen_b = QPen(QColor(0, 0, 0), 3); pen_w = QPen(QColor(255, 255, 255), 3, Qt.DashLine)
        def line(a, b):
            for pen in (pen_b, pen_w):
                p.setPen(pen); p.drawLine(cv.to_scr(*a), cv.to_scr(*b))
        if self.poly_pts:
            for a, b in zip(self.poly_pts, self.poly_pts[1:]): line(a, b)
            for pt in self.poly_pts:
                s = cv.to_scr(*pt); p.setPen(pen_b); p.setBrush(Qt.white)
                p.drawEllipse(s, HANDLE / 2, HANDLE / 2)
        s = self.editing
        if s is None: return
        if s['kind'] in ('rect', 'ellipse'):
            hs = self.handles(s)
            corners = [hs[k] for k in ('nw', 'ne', 'se', 'sw')]
            if s['kind'] == 'rect':
                for a, b in zip(corners, corners[1:] + corners[:1]): line(a, b)
            else:
                p.save(); c = cv.to_scr(s['cx'], s['cy']); p.translate(c)
                p.rotate(math.degrees(s['ang'])); p.scale(cv.scale, cv.scale)
                for pen in (QPen(QColor(0, 0, 0), 3 / cv.scale),
                            QPen(QColor(255, 255, 255), 3 / cv.scale, Qt.DashLine)):
                    p.setPen(pen); p.setBrush(Qt.NoBrush)
                    p.drawEllipse(QRectF(-s['hw'], -s['hh'], s['hw'] * 2, s['hh'] * 2))
                p.restore()
            line(hs['n'], hs['rot'])
            for pt in hs.values():
                sp = cv.to_scr(*pt); p.setPen(pen_b); p.setBrush(Qt.white)
                p.drawRect(QRectF(sp.x() - HANDLE / 2, sp.y() - HANDLE / 2, HANDLE, HANDLE))
        elif s['kind'] == 'polygon':
            for a, b in zip(s['pts'], s['pts'][1:] + s['pts'][:1]): line(a, b)
            for pt in s['pts']:
                sp = cv.to_scr(*pt); p.setPen(pen_b); p.setBrush(Qt.white)
                p.drawEllipse(sp, HANDLE / 2, HANDLE / 2)

    # ---------- mouse ----------
    def mode_of(self, e, tool=None):
        # rect/ellipse: plain=replace, Shift=add, Ctrl=subtract (unchanged)
        # polygon: plain/Shift=add, Ctrl=subtract
        # fuzzy: Shift=add, otherwise (plain/Ctrl)=subtract; no replace
        mods = e.modifiers()
        if tool == 'fuzzy':
            return 'add' if mods & Qt.ShiftModifier else 'subtract'
        if tool == 'polygon':
            return 'subtract' if mods & Qt.ControlModifier else 'add'
        if mods & Qt.ControlModifier: return 'subtract'
        if mods & Qt.ShiftModifier: return 'add'
        return 'replace'
    def press(self, pos, e):
        if self.img is None or e.button() != Qt.LeftButton: return
        x, y = pos; h, w = self.img.shape[:2]
        # handle drag on editing shape
        if self.editing is not None:
            tol = (HANDLE / 2 + 4) / self.canvas.scale
            if self.editing['kind'] in ('rect', 'ellipse'):
                for name, (hx, hy) in self.handles(self.editing).items():
                    if abs(x - hx) <= tol and abs(y - hy) <= tol:
                        self.drag = ('handle', name); return
                # dragging the provisional outline moves the whole shape
                if self.outline_dist(self.editing, x, y) <= 10 / self.canvas.scale:
                    s = self.editing
                    self.drag = ('move_shape', x, y, s['cx'], s['cy']); return
            elif self.editing['kind'] == 'polygon':
                for i, (hx, hy) in enumerate(self.editing['pts']):
                    if abs(x - hx) <= tol and abs(y - hy) <= tol:
                        self.drag = ('vertex', i); return
            self.confirm_editing()
        if self.tool in ('rect', 'ellipse'):
            self.edit_mode = self.mode_of(e)
            self.editing = {'kind': self.tool, 'cx': x, 'cy': y, 'hw': 0, 'hh': 0, 'ang': 0.0}
            self.drag = ('new', x, y)
        elif self.tool == 'polygon':
            if self.poly_pts is None:
                self.poly_pts = [(x, y)]; self.poly_mode = self.mode_of(e, tool='polygon')
            else:
                # vertices can be dragged to reshape even before closing;
                # a plain click on the start point still closes (on release)
                tol = (HANDLE / 2 + 4) / self.canvas.scale
                for i, (hx, hy) in enumerate(self.poly_pts):
                    if abs(x - hx) <= tol and abs(y - hy) <= tol:
                        self.drag = ('poly_vertex', i, x, y, False); return
                tol = 24 / self.canvas.scale
                sx, sy = self.poly_pts[0]
                if len(self.poly_pts) >= 3 and math.hypot(x - sx, y - sy) <= tol:
                    self.close_polygon()
                else:
                    self.poly_pts.append((x, y))
            self.canvas.update()
        elif self.tool == 'fuzzy':
            ix, iy = int(x), int(y)
            if 0 <= ix < w and 0 <= iy < h:
                self.threshold = 20  # always reset on click; drag adjusts only for this click
                self.drag = ('fuzzy', ix, iy, y, self.threshold, self.mode_of(e, tool='fuzzy'))
                self.fuzzy_preview()
    def close_polygon(self):
        if self.poly_pts and len(self.poly_pts) >= 3:
            self.editing = {'kind': 'polygon', 'pts': list(self.poly_pts)}
            self.edit_mode = self.poly_mode
        self.poly_pts = None; self.canvas.update()
    def double(self, pos, e):
        if self.tool == 'polygon' and self.poly_pts:
            # the first click of the double-click already added the final
            # vertex; keep that point and close from it to the start point
            self.close_polygon()
    def fuzzy_preview(self):
        _, ix, iy, _, _, mode = self.drag
        new = fuzzy_mask(self.img, ix, iy, self.threshold)
        self._fuzzy_new = new
        saved = self.mask; self.mask = self.combine(saved, new, mode)
        self.refresh_overlay(); self.mask = saved
        self.statusBar().showMessage(f'ファジー閾値: {self.threshold}')
        self.canvas.update()
    def _hover_cursor(self, pos):
        x, y = pos; tol = (HANDLE / 2 + 4) / self.canvas.scale
        cur = Qt.ArrowCursor
        if self.editing is not None and self.editing['kind'] in ('rect', 'ellipse'):
            if any(abs(x - hx) <= tol and abs(y - hy) <= tol
                   for hx, hy in self.handles(self.editing).values()):
                cur = Qt.CrossCursor
            elif self.outline_dist(self.editing, x, y) <= 10 / self.canvas.scale:
                cur = Qt.SizeAllCursor
        else:
            pts = []
            if self.poly_pts: pts = self.poly_pts
            elif self.editing is not None and self.editing['kind'] == 'polygon':
                pts = self.editing['pts']
            if any(abs(x - hx) <= tol and abs(y - hy) <= tol for hx, hy in pts):
                cur = Qt.SizeAllCursor
        self.canvas.setCursor(cur)
    def move(self, pos, e):
        if self.drag is None:
            if self.img is not None: self._hover_cursor(pos)
            return
        x, y = pos; kind = self.drag[0]
        if kind == 'new':
            _, sx, sy = self.drag; s = self.editing
            s['cx'], s['cy'] = (sx + x) / 2, (sy + y) / 2
            s['hw'], s['hh'] = abs(x - sx) / 2, abs(y - sy) / 2
        elif kind == 'handle':
            s = self.editing; name = self.drag[1]
            if name == 'rot':
                ang = math.atan2(y - s['cy'], x - s['cx']) + math.pi / 2
                if e.modifiers() & Qt.ShiftModifier:
                    step = math.radians(15); ang = round(ang / step) * step
                s['ang'] = ang
            else:
                c, sn = math.cos(-s['ang']), math.sin(-s['ang'])
                dx, dy = x - s['cx'], y - s['cy']
                lx, ly = dx * c - dy * sn, dx * sn + dy * c
                # anchor opposite side, allow flip via signed half-size
                if 'e' in name: s['cx'] += (lx - s['hw']) / 2 * math.cos(s['ang']); s['cy'] += (lx - s['hw']) / 2 * math.sin(s['ang']); s['hw'] = abs((lx + s['hw']) / 2) or .5
                if 'w' in name: s['cx'] += (lx + s['hw']) / 2 * math.cos(s['ang']); s['cy'] += (lx + s['hw']) / 2 * math.sin(s['ang']); s['hw'] = abs((s['hw'] - lx) / 2) or .5
                if 's' in name: s['cx'] -= (ly - s['hh']) / 2 * math.sin(s['ang']); s['cy'] += (ly - s['hh']) / 2 * math.cos(s['ang']); s['hh'] = abs((ly + s['hh']) / 2) or .5
                if 'n' in name: s['cx'] -= (ly + s['hh']) / 2 * math.sin(s['ang']); s['cy'] += (ly + s['hh']) / 2 * math.cos(s['ang']); s['hh'] = abs((s['hh'] - ly) / 2) or .5
        elif kind == 'vertex':
            self.editing['pts'][self.drag[1]] = (x, y)
        elif kind == 'poly_vertex':
            _, i, sx, sy, _ = self.drag
            moved = math.hypot(x - sx, y - sy) > 3 / self.canvas.scale
            self.drag = ('poly_vertex', i, sx, sy, moved)
            self.poly_pts[i] = (x, y)
        elif kind == 'move_shape':
            _, sx, sy, cx, cy = self.drag; s = self.editing
            s['cx'], s['cy'] = cx + (x - sx), cy + (y - sy)
        elif kind == 'fuzzy':
            _, ix, iy, sy, thr0, mode = self.drag
            self.threshold = int(min(510, max(0, thr0 + (sy - y))))
            self.fuzzy_preview(); return
        self.canvas.update()
    def release(self, pos, e):
        if self.drag and self.drag[0] == 'fuzzy':
            self.push_undo()
            self.mask = self.combine(self.mask, self._fuzzy_new, self.drag[5])
            self.refresh_overlay()
        elif self.drag and self.drag[0] == 'poly_vertex':
            # plain click (no drag) on the start point closes the polygon
            _, i, _, _, moved = self.drag
            if i == 0 and not moved and self.poly_pts and len(self.poly_pts) >= 3:
                self.drag = None; self.close_polygon(); return
        self.drag = None; self.canvas.update()

    # ---------- mosaic ----------
    def mosaic_repeat(self):
        if self.img is None: return
        if not self.mosaic_used:
            # First mosaic after launch: open the dialog (same as
            # Ctrl+Shift+F) instead of silently applying the initial 10px.
            self.mosaic_dialog(); return
        self.confirm_editing(); self.push_undo()
        self.img = apply_mosaic(self.img, self.mask, self.mosaic_size)
        self.canvas.update(); self.statusBar().showMessage(f'モザイク {self.mosaic_size}px 適用')
    def mosaic_dialog(self):
        if self.img is None: return
        self.confirm_editing()
        dlg = QDialog(self); dlg.setWindowTitle('モザイク'); dlg.setFont(QFont('', 14))
        lay = QVBoxLayout(dlg); lay.addWidget(QLabel(f'画像 {self.size_label()}'))
        lay.addWidget(QLabel('サイズ（ピクセル）'))
        spin = QSpinBox(); spin.setRange(1, 500); spin.setValue(self.mosaic_size)
        spin.setFont(QFont('', 16)); lay.addWidget(spin)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject); lay.addWidget(bb)
        def preview(v):
            self.preview = apply_mosaic(self.img, self.mask, v); self.canvas.update()
        spin.valueChanged.connect(preview); preview(spin.value())
        if dlg.exec() == QDialog.Accepted:
            self.mosaic_size = spin.value(); self.mosaic_used = True
            self.preview = None; self.mosaic_repeat()
        else:
            self.preview = None; self.canvas.update()

    # ---------- save ----------
    def current_path(self): return self.files[self.index] if self.files else None
    def save_m(self):
        p = self.current_path()
        if p is None: return
        # 一つ上の階層に「元フォルダ名_M」フォルダを作って同名保存
        # 例: C:\test\001.png -> C:\test_M\001.png
        dest_dir = p.parent.parent / (p.parent.name + '_M')
        self.saver.submit(self.img.copy(), dict(self.info), dest_dir / p.name)
        self.statusBar().showMessage('保存中…')
    def save_overwrite(self):
        p = self.current_path()
        if p is None: return
        # 現在開いているファイルへ上書き保存
        self.saver.submit(self.img.copy(), dict(self.info), p)
        self.statusBar().showMessage('保存中…')
    def save_as(self):
        p = self.current_path()
        if p is None: return
        # DontConfirmOverwrite: the confirmation below is the only one
        f, _ = QFileDialog.getSaveFileName(self, '名前を付けて保存',
                                           str(p), 'PNG (*.png)',
                                           options=QFileDialog.DontConfirmOverwrite)
        if not f: return
        dest = Path(f)
        if dest.exists() and QMessageBox.question(self, '', '上書きしますか？') != QMessageBox.Yes:
            return
        self.saver.submit(self.img.copy(), dict(self.info), dest)
        self.statusBar().showMessage('保存中…')
    def on_saved(self, dest, ok, err):
        if ok: self.statusBar().showMessage(f'保存しました: {Path(dest).parent.name}/{Path(dest).name}')
        else: QMessageBox.critical(self, '保存失敗', f'{dest}\n{err}')
    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.space_down = True
            self.canvas.begin_space_pan()
            e.accept(); return
        super().keyPressEvent(e)
    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.space_down = False
            self.canvas.end_space_pan()
            e.accept(); return
        super().keyReleaseEvent(e)
    def closeEvent(self, e):
        self.saver.wait_idle(); e.accept()

def main():
    app = QApplication(sys.argv)
    start = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    win = Main(start); win.show()
    if start is not None: win.canvas.fit()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
