"""Export models: OBJ, PLY, GLB (binary glTF), a standalone HTML viewer, and
the raw stitch graph as JSON (useful as structured training data)."""

from __future__ import annotations

import base64
import io
import json
import os
import struct

import numpy as np

from .mesh import Mesh


def _corners(mesh: Mesh):
    """Per-face-corner attributes, then de-duplicated into an indexed mesh.

    Corners that share position, colour and texture coordinate become one
    vertex, so smooth tube geometry stays compact while every face keeps its
    own flat colour."""
    F = mesh.faces
    V = mesh.vertices[F].reshape(-1, 3)
    N = (mesh.normals if mesh.normals is not None else np.zeros_like(mesh.vertices))[F].reshape(-1, 3)
    C = np.repeat(mesh.face_colors, 3, axis=0)
    UV = mesh.uvs.reshape(-1, 2) if mesh.uvs is not None else None
    vid = F.reshape(-1)
    key = [vid[:, None].astype(np.float64), np.round(C * 255)]
    if UV is not None:
        key.append(np.round(UV * 1000))
    key = np.hstack(key)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    idx = inverse.astype(np.uint32).reshape(-1, 3)
    return V[first], N[first], C[first], (UV[first] if UV is not None else None), idx


def _texture_png(mesh: Mesh) -> bytes:
    from PIL import Image
    t = np.asarray(mesh.texture)
    if t.ndim == 2:
        t = np.repeat(t[:, :, None], 3, axis=2)
    buf = io.BytesIO()
    Image.fromarray((np.clip(t, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def to_obj(mesh: Mesh, mtl_name: str | None = None) -> str:
    V, N, C, UV, idx = _corners(mesh)
    lines = ["# crochet-engine export", "# vertex colours as 'v x y z r g b'"]
    if mtl_name and UV is not None:
        lines += [f"mtllib {mtl_name}", "usemtl stitch"]
    lines += [f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" for v, c in zip(V, C)]
    lines += [f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}" for n in N]
    if UV is not None:
        lines += [f"vt {t[0]:.4f} {t[1]:.4f}" for t in UV]
        lines += [f"f {a + 1}/{a + 1}/{a + 1} {b + 1}/{b + 1}/{b + 1} {c + 1}/{c + 1}/{c + 1}" for a, b, c in idx]
    else:
        lines += [f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}" for a, b, c in idx]
    return "\n".join(lines) + "\n"


def to_ply(mesh: Mesh) -> str:
    V, N, C, _, idx = _corners(mesh)
    C8 = np.clip(C * 255 + 0.5, 0, 255).astype(int)
    head = ["ply", "format ascii 1.0", f"element vertex {len(V)}",
            "property float x", "property float y", "property float z",
            "property float nx", "property float ny", "property float nz",
            "property uchar red", "property uchar green", "property uchar blue",
            f"element face {len(idx)}", "property list uchar int vertex_indices", "end_header"]
    body = [f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f} {n[0]:.4f} {n[1]:.4f} {n[2]:.4f} {c[0]} {c[1]} {c[2]}"
            for v, n, c in zip(V, N, C8)]
    body += [f"3 {a} {b} {c}" for a, b, c in idx]
    return "\n".join(head + body) + "\n"


def to_glb(mesh: Mesh) -> bytes:
    """Binary glTF 2.0 (with the stitch texture when the mesh has one).
    glTF is y-up, so z-up model coordinates are rotated."""
    V, N, C, UV, idx = _corners(mesh)
    rot = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # z-up -> y-up
    V = (V @ rot.T).astype(np.float32)
    N = (N @ rot.T).astype(np.float32)
    # glTF vertex colours are linear; our colours are sRGB
    C = np.where(C <= 0.04045, C / 12.92, ((C + 0.055) / 1.055) ** 2.4).astype(np.float32)
    I = idx.astype(np.uint32).reshape(-1)
    textured = UV is not None and mesh.texture is not None
    blobs = [V.tobytes(), N.tobytes(), C.tobytes(), I.tobytes()]
    if textured:
        # glTF texture space has v pointing down the image
        T = np.stack([UV[:, 0], 1.0 - UV[:, 1]], axis=1).astype(np.float32)
        blobs += [T.tobytes(), _texture_png(mesh)]
    offsets, bin_data = [], b""
    for b in blobs:
        offsets.append(len(bin_data))
        bin_data += b + b"\x00" * ((4 - len(b) % 4) % 4)
    attrs = {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}
    material = {"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                         "roughnessFactor": 0.95}, "doubleSided": True}
    views = [
        {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(blobs[0]), "target": 34962},
        {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(blobs[1]), "target": 34962},
        {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(blobs[2]), "target": 34962},
        {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(blobs[3]), "target": 34963},
    ]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
         "min": V.min(0).tolist() if len(V) else [0, 0, 0], "max": V.max(0).tolist() if len(V) else [0, 0, 0]},
        {"bufferView": 1, "componentType": 5126, "count": len(N), "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": len(C), "type": "VEC3"},
        {"bufferView": 3, "componentType": 5125, "count": len(I), "type": "SCALAR"},
    ]
    gltf = {
        "asset": {"version": "2.0", "generator": "crochet-engine"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "crochet"}],
        "materials": [material],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 3, "material": 0}]}],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    if textured:
        views.append({"buffer": 0, "byteOffset": offsets[4], "byteLength": len(blobs[4]), "target": 34962})
        views.append({"buffer": 0, "byteOffset": offsets[5], "byteLength": len(blobs[5])})
        accessors.append({"bufferView": 4, "componentType": 5126, "count": len(V), "type": "VEC2"})
        attrs["TEXCOORD_0"] = 4
        gltf["images"] = [{"bufferView": 5, "mimeType": "image/png"}]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        gltf["textures"] = [{"sampler": 0, "source": 0}]
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    out = struct.pack("<III", 0x46546C67, 2, total)
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(bin_data), 0x004E4942) + bin_data
    return out


_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>html,body{{margin:0;height:100%;background:#f4f2ee;font-family:system-ui,sans-serif}}
#info{{position:absolute;left:12px;top:10px;color:#333;font-size:13px;background:#fffc;padding:6px 10px;border-radius:6px;max-width:40ch}}
canvas{{display:block}}</style></head>
<body><div id="info"><b>{title}</b><br>{stats}<br><span style="color:#777">drag to orbit, scroll to zoom</span></div>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}}}</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
const renderer = new THREE.WebGLRenderer({{antialias:true}});
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f2ee);
const camera = new THREE.PerspectiveCamera(35, innerWidth/innerHeight, 0.1, 5000);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8d7f70, 1.4));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(-3,5,4); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.5); fill.position.set(4,1,3); scene.add(fill);
const controls = new OrbitControls(camera, renderer.domElement);
new GLTFLoader().load('data:model/gltf-binary;base64,{glb}', (g) => {{
  const obj = g.scene;
  obj.traverse(o => {{ if (o.isMesh) {{ o.material.vertexColors = true; o.material.side = THREE.DoubleSide; }} }});
  scene.add(obj);
  const box = new THREE.Box3().setFromObject(obj);
  const c = box.getCenter(new THREE.Vector3()); const r = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(c); camera.position.set(c.x + r*0.6, c.y + r*0.45, c.z + r*0.9); controls.update();
}});
addEventListener('resize', () => {{ camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); }});
renderer.setAnimationLoop(() => {{ controls.update(); renderer.render(scene, camera); }});
</script></body></html>
"""


def to_html(mesh: Mesh, title: str = "crochet model", stats: str = "") -> str:
    glb = base64.b64encode(to_glb(mesh)).decode()
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _HTML.format(title=esc(title), stats=esc(stats), glb=glb)


def graph_to_dict(model) -> dict:
    """Stitch-level data: every stitch with its parents, row, type and 3D position."""
    g = model.graph
    P = model.positions
    return {
        "name": model.pattern.name,
        "parts": [{"name": p.name, "mode": p.mode, "foundation": p.foundation, "rows": p.rows,
                   "row_labels": p.labels, "anchor": p.anchor, "closer": p.closer} for p in g.parts],
        "nodes": [{"id": n.id, "kind": n.kind, "part": n.part, "row": n.row, "parents": n.parents,
                   "loop": n.loop, "color": n.color, "pos": [round(float(x), 4) for x in P[n.id]]}
                  for n in g.nodes],
        "diagnostics": [str(d) for d in g.diagnostics],
    }


def export_model(model, path: str, style: str = "stitch") -> None:
    """Write a model to `path`; the format follows the extension
    (.obj .ply .glb .html .json).  The default "stitch" style carries a stitch
    texture (OBJ writes a .mtl and a .png next to the file)."""
    ext = path.rsplit(".", 1)[-1].lower()
    if ext == "json":
        with open(path, "w") as f:
            json.dump(graph_to_dict(model), f)
        return
    mesh = model.mesh(style)
    if ext == "obj":
        stem = os.path.splitext(os.path.basename(path))[0]
        if mesh.uvs is not None and mesh.texture is not None:
            folder = os.path.dirname(path)
            with open(os.path.join(folder, stem + "_stitch.png"), "wb") as f:
                f.write(_texture_png(mesh))
            with open(os.path.join(folder, stem + ".mtl"), "w") as f:
                f.write(f"newmtl stitch\nKd 1 1 1\nKa 0 0 0\nKs 0 0 0\nillum 1\nmap_Kd {stem}_stitch.png\n")
            data = to_obj(mesh, stem + ".mtl")
        else:
            data = to_obj(mesh)
    elif ext == "ply":
        data = to_ply(mesh)
    elif ext == "glb":
        with open(path, "wb") as f:
            f.write(to_glb(mesh))
        return
    elif ext in ("html", "htm"):
        r = model.report()
        stats = f"{r['total_stitches']} stitches, {len(r['parts'])} part(s)"
        data = to_html(mesh, model.pattern.name, stats)
    else:
        raise ValueError(f"unsupported export format: .{ext}")
    with open(path, "w") as f:
        f.write(data)
