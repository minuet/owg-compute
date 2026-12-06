"""3D globe preview page (rotatable, climate-coloured) for generated planets, for the user to judge the look (RULES.md B9b).

Usage: .venv/bin/python planet-history-sim/requirements_check/planet_preview.py <out.html> <terrain name> ...
Terrain: topography/terrain.py output (terrain_io); look.json / migration.json in the terrain folder are shown if present.
Template: preview_template.html. (The rifted-margin colouring of the force-model era needs conjugate pairs from the plate
history and is not drawn until conjugate_check.py is rewired.)"""
from owg_paths import res   # results/<layer>/ (common/owg_paths.py)
import json, os, re, sys, base64, io, numpy as np
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from planet_screen import screen, LAT, LON
import terrain_io as TIO
from climate_rough import climate_grid
from pathlib import Path
COL = np.array([[22,110,60],[196,180,90],[226,196,140],[170,190,110],[80,150,80],[60,105,95],[150,160,140],[245,248,252],[200,200,210]], float)/255
W, H = 2048, 1024
lat = np.radians(90 - (np.arange(H) + 0.5) * 180 / H); lon = np.radians(-180 + (np.arange(W) + 0.5) * 360 / W)
la, lo = np.meshgrid(lat, lon, indexing="ij")
G = np.c_[(np.cos(la) * np.cos(lo)).ravel(), (np.cos(la) * np.sin(lo)).ravel(), np.sin(la).ravel()]
def b64(arr, **kw):
    buf = io.BytesIO(); plt.imsave(buf, arr, format="jpeg", pil_kwargs={"quality": 88}, **kw); return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
items = []
for rank, s in enumerate(sys.argv[2:], 1):
    T = TIO.load(s); src = T["dir"]; R_PLANET = T["radius_km"]; fine = True
    r = screen(s)
    e1 = np.nan_to_num(TIO.on_cells(T, LAT, LON), nan=0.0); B1 = climate_grid(e1, e1 > 0, R_PLANET)["B"]   # as planet_screen
    elev = np.nan_to_num(TIO.on_cells(T, np.degrees(lat), np.degrees(lon)), nan=-4000.0)   # display only: no height drawn as deep sea
    land = elev > 0
    # smooth biome boundaries: bilinear upsampling of each biome's 1-degree share, then the strongest one wins
    # (nearest-cell upsampling drew 1-degree stair steps); sea cells take the nearest land biome first
    i0, j0 = ndimage.distance_transform_edt(B1 < 0, return_distances=False, return_indices=True)
    B1f = B1[i0, j0]
    oh = np.stack([(B1f == k).astype(float) for k in range(9)])
    oh = np.stack([ndimage.zoom(np.pad(o, ((0, 0), (1, 1)), mode="wrap"), (H / 180, (W + 2 * W / 360) / 362), order=1)[:H, :W] for o in oh])
    B = np.argmax(oh, axis=0)
    B = np.where(B1[(np.arange(H) * 180 // H)[:, None], (np.arange(W) * 360 // W)[None, :]] >= 0, B, -1)
    dist, idx = ndimage.distance_transform_edt(B < 0, return_distances=True, return_indices=True)
    Bn = B[idx[0], idx[1]]
    # remote islands (> ~300 km from any climate land cell): climate by latitude instead of the nearest continent
    alat = np.abs(np.degrees(lat))[:, None] * np.ones((1, W))
    Blat = np.select([alat < 15, alat < 30, alat < 45, alat < 58, alat < 68], [0, 1, 4, 5, 6], 7)
    B = np.where(B >= 0, B, np.where(dist * (20000 / H) > 300, Blat, Bn))
    img = np.empty((H, W, 3))
    # sea floor drawn from smoothed depth (~60 km): the 22 km grid shows arc ridges as rows of beads otherwise
    sea = ndimage.gaussian_filter(np.where(land, -200.0, elev), 3.0, mode="wrap")
    dd = np.clip(-sea / 6000, 0, 1)[..., None] ** 0.7
    img[:] = (1 - dd) * np.array([95, 160, 205]) / 255 + dd * np.array([14, 38, 85]) / 255
    img[land] = COL[np.clip(B[land], 0, 8)]
    for c in range(3): img[..., c] = ndimage.gaussian_filter(img[..., c], 0.7, mode="wrap")
    gy, gx = np.gradient(np.where(land, elev, 0))
    img = np.where(land[..., None], np.clip(img * np.clip(1 - (gx - gy) / 700, 0.7, 1.2)[..., None], 0, 1), img)
    # landmasses and islands at this resolution
    cell = (np.pi * R_PLANET / H) ** 2 * np.cos(lat)[:, None] * np.ones((1, W))
    lab, n = ndimage.label(land)
    for y in range(H):
        a_, b_ = lab[y, 0], lab[y, -1]
        if a_ and b_ and a_ != b_: lab[lab == b_] = a_
    ids = np.unique(lab[lab > 0]); areas = ndimage.sum(cell, lab, ids); tot = areas.sum()
    big = sorted([a / tot for a in areas if a / tot >= 0.03], reverse=True)
    polar = float(cell[land & (np.abs(np.degrees(lat))[:, None] > 60)].sum() / cell[land].sum())
    st = r["story_starts"][0] if r["story_starts"] else [0, 0, 0, "none"]
    lk = json.loads((src / "look.json").read_text()) if (src / "look.json").exists() else None
    if lk:                                       # continents as look_check counts them (close straits merged, B9b)
        big = lk["continents"]
    mg = json.loads((src / "migration.json").read_text()) if (src / "migration.json").exists() else None
    items.append(dict(seed=s, rank=rank, strict=False, preview=True, hab=round(r["habitable"]*100,1), des=round(r["desert"]*100,1), cold=round(r["cold"]*100,1),
        ice=round(r["shares"][7]*100,1), tun=round(r["shares"][6]*100,1), rift=r["rift_start"], riftkm=None, start=[st[1], st[2]],
        big=[round(b*100) for b in big], polar=round(polar*100), walk=mg and round(mg["walk_or_raft_150km"]*100), boat=mg and round(mg["coastal_boat_1200km"]*100), finedata=fine,
        islands=int(np.sum((areas >= 1000) & (areas < 0.01 * tot))), tex=b64(img),
        bump=b64(np.clip(np.where(land, 0.25 + elev / 5000 * 0.75, 0.25 * (1 + elev / 7000)), 0, 1), cmap="gray", vmin=0, vmax=1)))
    print(s, "fine" if fine else "coarse", "landmasses", [round(b*100) for b in big], "islands", items[-1]["islands"])
page = open(Path(__file__).resolve().parent / "preview_template.html").read()
page = re.sub(r"const P = \[.*?\];\n", lambda m: "const P = " + json.dumps(items) + ";\n", page, count=1, flags=re.S)
page = page.replace("<title>候选星球地球仪</title>", "<title>新星球预览</title>").replace("<h1>候选星球地球仪</h1>", "<h1>新星球预览</h1>")
page = re.sub(r'<p class="sub">12 颗候选，按离目标的远近排序。', '<p class="sub">按新方法生成的预览，还没做科学检查和筛选，先看样子。', page)
page = page.replace('tags.push(p.strict ?', 'if (p.preview) tags.push(`<span class="tag">预览：还没做科学检查</span>`); else tags.push(p.strict ?')
page = page.replace('tags.push(p.rift ? `<span class="tag rift">起点旁有裂谷（约 ${p.riftkm} km）</span>` : `<span class="tag">起点靠高山</span>`);',
                    'tags.push(p.preview ? `<span class="tag">岛屿（≥ 1000 km²）${p.islands} 个</span>` : (p.rift ? `<span class="tag rift">起点旁有裂谷（约 ${p.riftkm} km）</span>` : `<span class="tag">起点靠高山</span>`));')
page = page.replace("<span>第 ${p.rank} 名${p.walk != null ? \" · 已细查\" : \"\"}</span>", "<span>${p.preview ? \"预览\" : \"第 \" + p.rank + \" 名\"}</span>")
page = page.replace('<h2>星球 ${p.seed} <span class="hint">第 ${p.rank} 名</span></h2>', '<h2>星球 ${p.seed}</h2>')
page = re.sub(r'<p class="note"><b>已知问题：</b>.*?</p>', '<p class="note">陆地按粗略气候着色，地形起伏放大了一些。红色标记是可能的故事起点（雨林挨着草原的地方）。这是预览：先看大陆、海岸和岛屿像不像一颗真的星球。' + ('<br><b>彩色粗点</b>：同一种颜色的两段海岸，原来是连在一起的一块大陆，后来裂开、漂远了（只标现在相隔 800 km 以上的）。' if os.environ.get("MARGINS") == "1" else '') + '</p>', page, flags=re.S)
open(sys.argv[1], "w").write(page)
print("page", len(page) // 1024, "KB")
