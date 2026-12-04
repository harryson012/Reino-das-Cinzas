#!/usr/bin/env python3
"""Gera o cavalo e o lobo das montarias (low-poly, cores por vértice).

Saídas:
  src/mounts_data.json      -> peças, pivôs e triângulos usados pelo jogo
  release/modelos/cavalo.glb e lobo.glb -> abrem no Blender (Arquivo > Importar > glTF)
                               com a hierarquia de ossos e as animações parado/andar/galope

Sistema: +Z é a frente (focinho), +Y é para cima, metros.
"""
import json, math, os, struct, random
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG = 8


def ring(c, rx, ry, n=SEG, tilt=0.0):
    """anel elíptico no plano XY (perpendicular a Z), com inclinação opcional em X"""
    pts = []
    for i in range(n):
        a = i / n * math.tau + math.pi / n
        x, y = math.cos(a) * rx, math.sin(a) * ry
        z = -y * math.sin(tilt)
        y = y * math.cos(tilt)
        pts.append((c[0] + x, c[1] + y, c[2] + z))
    return pts


def ring_y(c, rx, rz, n=SEG):
    """anel no plano XZ (perpendicular a Y) — para pernas e cauda"""
    return [(c[0] + math.cos(i / n * math.tau) * rx, c[1], c[2] + math.sin(i / n * math.tau) * rz) for i in range(n)]


class Part:
    def __init__(self, name, parent, pivot):
        self.name, self.parent, self.pivot = name, parent, list(pivot)
        self.tris = []  # (p0,p1,p2,cor)

    def tri(self, a, b, c, col, ref=None, both=False):
        if ref is not None:
            A, B_, C = np.array(a), np.array(b), np.array(c)
            n = np.cross(B_ - A, C - A)
            if np.dot(n, (A + B_ + C) / 3 - np.array(ref)) < 0: b, c = c, b
        self.tris.append((a, b, c, col))
        if both: self.tris.append((a, c, b, col))

    def loft(self, rings, cols, cap0=True, cap1=True, jit=0.05, seed=1):
        rnd = random.Random(seed)
        n = len(rings[0])
        for k in range(len(rings) - 1):
            A, B = rings[k], rings[k + 1]
            col = cols[min(k, len(cols) - 1)]
            ref = ((np.mean(A, axis=0) + np.mean(B, axis=0)) / 2).tolist()
            for i in range(n):
                j = (i + 1) % n
                v = 1 + (rnd.random() - 0.5) * jit
                cc = [min(1, x * v) for x in col]
                self.tri(A[i], B[i], B[j], cc, ref)
                self.tri(A[i], B[j], A[j], cc, ref)
        if cap0:
            c = np.mean(rings[0], axis=0).tolist(); ref = np.mean(rings[1], axis=0).tolist()
            for i in range(n):
                self.tri(c, rings[0][(i + 1) % n], rings[0][i], cols[0], ref)
        if cap1:
            c = np.mean(rings[-1], axis=0).tolist(); ref = np.mean(rings[-2], axis=0).tolist()
            for i in range(n):
                self.tri(c, rings[-1][i], rings[-1][(i + 1) % n], cols[-1], ref)

    def box(self, c, s, col):
        x, y, z = c; a, b, d = s[0] / 2, s[1] / 2, s[2] / 2
        P = [(x - a, y - b, z - d), (x + a, y - b, z - d), (x + a, y + b, z - d), (x - a, y + b, z - d),
             (x - a, y - b, z + d), (x + a, y - b, z + d), (x + a, y + b, z + d), (x - a, y + b, z + d)]
        for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]:
            self.tri(P[f[0]], P[f[1]], P[f[2]], col, c); self.tri(P[f[0]], P[f[2]], P[f[3]], col, c)

    def cone(self, base, tip, r, col, n=5):
        R = ring_y(base, r, r, n); ref = ((np.array(base) * 2 + np.array(tip)) / 3).tolist()
        for i in range(n):
            self.tri(R[i], tip, R[(i + 1) % n], col, ref)
            self.tri(R[i], R[(i + 1) % n], base, col, (np.array(base) + [0, 0.01, 0]).tolist() if tip[1] < base[1] else (np.array(base) - [0, -0.01, 0]).tolist())


def leg(parts, name, parent, hip, upper_len, lower_len, r0, r1, col_up, col_lo, hoof_col, hoof=True, paw=False):
    x, y, z = hip
    up = Part(name + '_sup', parent, hip)
    knee = (x, y - upper_len, z + (0.02 if not paw else 0.0))
    up.loft([ring_y((x, y + 0.04, z), r0 * 1.15, r0 * 1.3), ring_y((x, y - upper_len * 0.5, z), r0, r0 * 1.1), ring_y(knee, r1 * 1.1, r1 * 1.15)], [col_up, col_up])
    lo = Part(name + '_inf', name + '_sup', knee)
    foot = (knee[0], knee[1] - lower_len, knee[2])
    lo.loft([ring_y(knee, r1 * 1.1, r1 * 1.15), ring_y((x, knee[1] - lower_len * 0.6, knee[2]), r1 * 0.8, r1 * 0.85), ring_y(foot, r1 * 0.85, r1 * 0.9)], [col_lo, col_lo])
    if hoof:
        lo.loft([ring_y(foot, r1 * 0.95, r1 * 1.0), ring_y((foot[0], foot[1] - 0.06, foot[2] + 0.01), r1 * 1.15, r1 * 1.3)], [hoof_col], cap0=False)
    if paw:
        lo.box((foot[0], foot[1] - 0.02, foot[2] + 0.03), (r1 * 2.2, 0.05, r1 * 3.2), hoof_col)
    parts += [up, lo]


def horse():
    B, D, M, H, L = [0.46, 0.28, 0.15], [0.36, 0.21, 0.11], [0.12, 0.08, 0.06], [0.08, 0.07, 0.06], [0.95, 0.92, 0.88]
    P = []
    body = Part('corpo', None, (0, 0.9, 0))
    zs = [(-0.62, 0.98, 0.09, 0.09), (-0.56, 0.96, 0.18, 0.19), (-0.42, 0.94, 0.23, 0.24), (-0.2, 0.9, 0.22, 0.25), (0.05, 0.9, 0.21, 0.25), (0.3, 0.95, 0.2, 0.25), (0.46, 1.0, 0.16, 0.2), (0.53, 1.05, 0.09, 0.12)]
    body.loft([ring((0, y, z), rx, ry) for z, y, rx, ry in zs], [B] * 7, seed=3)
    P.append(body)
    sela = Part('sela', 'corpo', (0, 1.15, 0.0))
    sela.box((0, 1.16, 0.02), (0.38, 0.05, 0.36), [0.3, 0.16, 0.08])
    sela.box((0, 1.2, -0.13), (0.3, 0.07, 0.06), [0.3, 0.16, 0.08])
    sela.box((0, 1.19, 0.16), (0.16, 0.09, 0.05), [0.3, 0.16, 0.08])
    sela.box((0, 1.12, 0.02), (0.46, 0.1, 0.38), [0.32, 0.09, 0.07])
    for sx in (1, -1):
        sela.box((sx * 0.25, 0.9, 0.04), (0.02, 0.28, 0.04), [0.15, 0.1, 0.06])
        sela.box((sx * 0.26, 0.74, 0.04), (0.05, 0.04, 0.08), [0.55, 0.55, 0.58])
    P.append(sela)
    neck = Part('pescoco', 'corpo', (0, 1.02, 0.42))
    neck.loft([ring((0, 1.0, 0.4), 0.13, 0.18, tilt=0.9), ring((0, 1.16, 0.55), 0.11, 0.14, tilt=0.9), ring((0, 1.32, 0.66), 0.085, 0.11, tilt=0.8), ring((0, 1.42, 0.72), 0.07, 0.09, tilt=0.6)], [B, B, B], seed=5)
    for i in range(9):  # crina
        t = i / 8; z = 0.4 + t * 0.32; y = 1.17 + t * 0.29
        neck.tri((-0.015, y, z - 0.05), (0.015, y, z - 0.05), (0, y + 0.08 - t * 0.03, z - 0.09), M, both=True)
        neck.tri((0, y + 0.08 - t * 0.03, z - 0.09), (0.015, y, z - 0.05), (0, y - 0.02, z + 0.02), M, both=True)
        neck.tri((0, y + 0.08 - t * 0.03, z - 0.09), (0, y - 0.02, z + 0.02), (-0.015, y, z - 0.05), M, both=True)
    P.append(neck)
    head = Part('cabeca', 'pescoco', (0, 1.42, 0.72))
    head.loft([ring((0, 1.44, 0.68), 0.075, 0.09, tilt=-0.3), ring((0, 1.42, 0.78), 0.07, 0.085, tilt=-0.5), ring((0, 1.33, 0.9), 0.06, 0.07, tilt=-0.6), ring((0, 1.26, 0.98), 0.05, 0.055, tilt=-0.7)], [B, B, D], seed=7)
    for sx in (1, -1):
        head.cone((sx * 0.045, 1.52, 0.7), (sx * 0.06, 1.62, 0.68), 0.025, B)
        head.box((sx * 0.07, 1.45, 0.8), (0.012, 0.03, 0.03), [0.03, 0.03, 0.03])
    head.box((0, 1.4, 0.78), (0.16, 0.02, 0.02), [0.2, 0.12, 0.07])
    for i in range(4):
        head.tri((-0.02, 1.52 - i * 0.01, 0.69), (0.02, 1.52 - i * 0.01, 0.69), (0, 1.5 - i * 0.02, 0.8 + i * 0.01), M, both=True)
    P.append(head)
    tail = Part('cauda', 'corpo', (0, 0.98, -0.6))
    tail.loft([ring_y((0, 0.98, -0.6), 0.05, 0.05), ring_y((0, 0.85, -0.7), 0.07, 0.07), ring_y((0, 0.68, -0.76), 0.06, 0.07), ring_y((0, 0.5, -0.78), 0.03, 0.03)], [M, M, M], seed=9)
    P.append(tail)
    for nm, hip in [('pata_ef', (0.13, 0.85, 0.36)), ('pata_df', (-0.13, 0.85, 0.36)), ('pata_et', (0.13, 0.86, -0.42)), ('pata_dt', (-0.13, 0.86, -0.42))]:
        white = nm in ('pata_et', 'pata_df')
        leg(P, nm, 'corpo', hip, 0.4, 0.38, 0.075, 0.042, B, L if white else D, H)
    return P


def wolf():
    G1, G2, Dk, W = [0.36, 0.35, 0.34], [0.26, 0.25, 0.25], [0.12, 0.11, 0.11], [0.75, 0.74, 0.72]
    P = []
    body = Part('corpo', None, (0, 0.62, 0))
    zs = [(-0.5, 0.66, 0.08, 0.08), (-0.45, 0.64, 0.15, 0.16), (-0.3, 0.62, 0.17, 0.18), (-0.05, 0.62, 0.18, 0.2), (0.2, 0.66, 0.2, 0.23), (0.36, 0.7, 0.17, 0.2), (0.44, 0.74, 0.1, 0.12)]
    body.loft([ring((0, y, z), rx, ry) for z, y, rx, ry in zs], [G1, G1, G1, G2, G2, G1], seed=11)
    for i in range(10):  # pelagem eriçada no dorso
        z = -0.4 + i * 0.09; y = 0.8 + 0.03 * math.sin(i)
        body.tri((-0.03, y - 0.03, z - 0.04), (0.03, y - 0.03, z - 0.04), (0, y + 0.05, z - 0.07), Dk, both=True)
    sela = Part('sela', 'corpo', (0, 0.84, 0))
    sela.box((0, 0.84, 0.02), (0.34, 0.05, 0.32), [0.3, 0.16, 0.08])
    sela.box((0, 0.79, 0.02), (0.44, 0.12, 0.38), [0.2, 0.22, 0.32])
    for sx in (1, -1):
        sela.box((sx * 0.22, 0.6, 0.04), (0.02, 0.26, 0.04), [0.15, 0.1, 0.06])
    P += [body, sela]
    neck = Part('pescoco', 'corpo', (0, 0.72, 0.38))
    neck.loft([ring((0, 0.7, 0.36), 0.15, 0.18, tilt=0.6), ring((0, 0.8, 0.48), 0.12, 0.14, tilt=0.5), ring((0, 0.86, 0.56), 0.1, 0.11, tilt=0.4)], [G1, W], seed=13)
    P.append(neck)
    head = Part('cabeca', 'pescoco', (0, 0.86, 0.56))
    head.loft([ring((0, 0.88, 0.52), 0.1, 0.1), ring((0, 0.88, 0.62), 0.09, 0.09), ring((0, 0.85, 0.72), 0.055, 0.05), ring((0, 0.83, 0.82), 0.035, 0.03)], [G1, G1, G2], seed=15)
    head.box((0, 0.84, 0.83), (0.035, 0.03, 0.02), [0.05, 0.05, 0.05])
    for sx in (1, -1):
        head.cone((sx * 0.05, 0.96, 0.56), (sx * 0.06, 1.06, 0.54), 0.03, G2, n=4)
        head.box((sx * 0.06, 0.92, 0.66), (0.012, 0.018, 0.025), [1, 0.75, 0.2])
    P.append(head)
    tail = Part('cauda', 'corpo', (0, 0.68, -0.48))
    tail.loft([ring_y((0, 0.68, -0.48), 0.05, 0.05), ring_y((0, 0.6, -0.6), 0.08, 0.08), ring_y((0, 0.48, -0.68), 0.08, 0.08), ring_y((0, 0.36, -0.7), 0.03, 0.03)], [G1, G1, Dk], seed=17)
    P.append(tail)
    for nm, hip in [('pata_ef', (0.1, 0.6, 0.3)), ('pata_df', (-0.1, 0.6, 0.3)), ('pata_et', (0.1, 0.6, -0.36)), ('pata_dt', (-0.1, 0.6, -0.36))]:
        leg(P, nm, 'corpo', hip, 0.3, 0.27, 0.06, 0.035, G1, G2, Dk, hoof=False, paw=True)
    return P


# ---------- animações (as mesmas fórmulas usadas no jogo, em mounts3d.js) ----------
LEG_PHASE = {'walk': {'pata_et': 0.0, 'pata_ef': 0.25, 'pata_dt': 0.5, 'pata_df': 0.75},
             'gallop': {'pata_et': 0.0, 'pata_dt': 0.08, 'pata_ef': 0.45, 'pata_df': 0.55}}


def pose(clip, t, wolf_=False):
    """devolve {peça: (rx, ry, rz)} e o deslocamento vertical do corpo"""
    r = {}
    if clip == 'idle':
        r['cauda'] = (0.15, 0, 0.18 * math.sin(t * 2.1))
        r['cabeca'] = (0.06 * math.sin(t * 0.9), 0.05 * math.sin(t * 0.5), 0)
        r['pescoco'] = (0.04 * math.sin(t * 0.9 + 0.5), 0, 0)
        r['corpo'] = (0.01 * math.sin(t * 1.6), 0, 0)
        return r, 0.005 * math.sin(t * 1.6)
    per = 1.1 if clip == 'walk' else 0.55
    amp_u, amp_l = (0.35, 0.6) if clip == 'walk' else (0.75, 1.0)
    ph = t / per
    for leg_, o in LEG_PHASE[clip].items():
        a = (ph + o) * math.tau
        r[leg_ + '_sup'] = (amp_u * math.sin(a), 0, 0)
        r[leg_ + '_inf'] = (max(0.0, -math.cos(a)) * amp_l, 0, 0)
    a = ph * math.tau
    if clip == 'gallop':
        r['corpo'] = (0.08 * math.sin(a), 0, 0)
        r['pescoco'] = (-0.12 * math.sin(a), 0, 0)
        r['cauda'] = (0.5 + 0.15 * math.sin(a), 0, 0.1 * math.sin(a * 0.5))
        lift = 0.06 * abs(math.sin(a))
    else:
        r['corpo'] = (0.02 * math.sin(a * 2), 0, 0.02 * math.sin(a))
        r['pescoco'] = (0.06 * math.sin(a * 2), 0, 0)
        r['cauda'] = (0.2, 0, 0.12 * math.sin(a))
        lift = 0.015 * abs(math.sin(a * 2))
    return r, lift


# ---------- exportação ----------
def to_json(parts):
    out = []
    for p in parts:
        pos, col = [], []
        for a, b, c, cc in p.tris:
            for v in (a, b, c):
                pos += [round(v[0], 4), round(v[1], 4), round(v[2], 4)]
            col += [round(x, 3) for x in cc]
        out.append({'name': p.name, 'parent': p.parent, 'pivot': [round(x, 4) for x in p.pivot], 'pos': pos, 'col': col})
    return out


def quat_from_euler(rx, ry, rz):
    # ordem X depois Y depois Z (igual à do jogo: rx * ry * rz)
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    qx = (sx, 0, 0, cx); qy = (0, sy, 0, cy); qz = (0, 0, sz, cz)

    def mul(a, b):
        ax, ay, az, aw = a; bx, by, bz, bw = b
        return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)
    return mul(mul(qx, qy), qz)


def write_glb(parts, path, wolf_=False):
    byname = {p.name: p for p in parts}
    buf = bytearray(); views, accs, meshes, nodes = [], [], [], []

    def add(data, target=None, fmt='f', comp=5126, typ='VEC3', count=None, mn=None, mx=None):
        nonlocal buf
        while len(buf) % 4: buf.append(0)
        off = len(buf); b = struct.pack('<' + fmt * len(data), *data); buf += b
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(b)}
        if target: v['target'] = target
        views.append(v)
        a = {'bufferView': len(views) - 1, 'componentType': comp, 'count': count, 'type': typ}
        if mn is not None: a['min'] = mn; a['max'] = mx
        accs.append(a); return len(accs) - 1

    for p in parts:
        piv = np.array(p.pivot)
        P = []; N = []; C = []
        for a, b, c, cc in p.tris:
            A, Bv, Cv = np.array(a) - piv, np.array(b) - piv, np.array(c) - piv
            n = np.cross(Bv - A, Cv - A); ln = np.linalg.norm(n) or 1; n = n / ln
            for v in (A, Bv, Cv): P += v.tolist(); N += n.tolist(); C += list(cc) + [1.0]
        Pa = np.array(P).reshape(-1, 3)
        ia = add(P, 34962, count=len(P) // 3, mn=Pa.min(0).tolist(), mx=Pa.max(0).tolist())
        ina = add(N, 34962, count=len(N) // 3)
        ica = add(C, 34962, typ='VEC4', count=len(C) // 4)
        meshes.append({'name': p.name, 'primitives': [{'attributes': {'POSITION': ia, 'NORMAL': ina, 'COLOR_0': ica}, 'material': 0}]})
        par = byname[p.parent].pivot if p.parent else [0, 0, 0]
        nodes.append({'name': p.name, 'mesh': len(meshes) - 1, 'translation': (piv - np.array(par)).tolist()})
    for i, p in enumerate(parts):
        ch = [j for j, q in enumerate(parts) if q.parent == p.name]
        if ch: nodes[i]['children'] = ch
    roots = [i for i, p in enumerate(parts) if not p.parent]
    nodes.append({'name': 'lobo' if wolf_ else 'cavalo', 'children': roots}); root = len(nodes) - 1
    # animações
    anims = []
    for clip, dur in [('idle', 6.0), ('walk', 1.1), ('gallop', 0.55)]:
        fps = 24; n = int(round(dur * fps)) + 1; times = [i / fps for i in range(n)]
        ta = add(times, None, typ='SCALAR', count=n, mn=[0.0], mx=[times[-1]])
        samplers, channels = [], []
        for i, p in enumerate(parts):
            q = []; tr = []
            for t in times:
                r, lift = pose(clip, t, wolf_)
                rx, ry, rz = r.get(p.name, (0, 0, 0)); q += list(quat_from_euler(rx, ry, rz))
                if not p.parent:
                    tr += [0, lift, 0]
            qa = add(q, None, typ='VEC4', count=n)
            samplers.append({'input': ta, 'output': qa, 'interpolation': 'LINEAR'}); channels.append({'sampler': len(samplers) - 1, 'target': {'node': i, 'path': 'rotation'}})
            if not p.parent:
                base = np.array(p.pivot)
                tr = [v + base[k % 3] for k, v in enumerate(tr)]
                tta = add(tr, None, count=n)
                samplers.append({'input': ta, 'output': tta, 'interpolation': 'LINEAR'}); channels.append({'sampler': len(samplers) - 1, 'target': {'node': i, 'path': 'translation'}})
        anims.append({'name': {'idle': 'parado', 'walk': 'andar', 'gallop': 'galope'}[clip], 'samplers': samplers, 'channels': channels})
    for i, p in enumerate(parts):
        if not p.parent: nodes[i]['translation'] = p.pivot
    gl = {'asset': {'version': '2.0', 'generator': 'Reino das Cinzas — HarryStudios'}, 'scene': 0, 'scenes': [{'nodes': [root]}], 'nodes': nodes, 'meshes': meshes,
          'materials': [{'name': 'cores', 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0, 'roughnessFactor': 0.9}}],
          'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(buf)}], 'animations': anims}
    js = json.dumps(gl, separators=(',', ':')).encode()
    while len(js) % 4: js += b' '
    while len(buf) % 4: buf.append(0)
    out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'wb').write(out)


if __name__ == '__main__':
    H, W = horse(), wolf()
    json.dump({'cavalo': to_json(H), 'lobo': to_json(W)}, open(os.path.join(ROOT, 'src', 'mounts_data.json'), 'w'), separators=(',', ':'))
    write_glb(H, os.path.join(ROOT, 'release', 'modelos', 'cavalo.glb'))
    write_glb(W, os.path.join(ROOT, 'release', 'modelos', 'lobo.glb'), True)
    print('cavalo', sum(len(p.tris) for p in H), 'triângulos;', 'lobo', sum(len(p.tris) for p in W), 'triângulos')
