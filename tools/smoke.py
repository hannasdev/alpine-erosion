"""Run in a fresh Blender session from the repository root."""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alpine_erosion

alpine_erosion.register()
bpy.ops.mesh.primitive_grid_add(x_subdivisions=161, y_subdivisions=101, size=5000)
obj = bpy.context.active_object
for vertex in obj.data.vertices:
    x, y, _ = vertex.co
    vertex.co.z = (1250 + 140 * np.sin(x / 345)) * np.exp(-(y / 1000)**2) - 30

def generate():
    assert bpy.ops.mesh.alpine_erode(steps=3) == {'FINISHED'}
    keys = obj.data.shape_keys.key_blocks
    assert len(keys) == 16
    assert abs(keys['Alpine | Angular crest'].value - .55) < 1e-5
    assert abs(keys['Alpine | Summit directions'].value - .9) < 1e-5
    data = np.empty((len(keys), len(obj.data.vertices) * 3), dtype='f')
    for key, row in zip(keys, data):
        key.data.foreach_get('co', row)
    assert np.isfinite(data).all()
    assert np.any(data[1:] != data[0])
    assert 'AlpineDrainage' in obj.data.attributes
    return data

assert np.array_equal(generate(), generate())
alpine_erosion.unregister()
print('PASS: reproducible Alpine Erosion layers')

