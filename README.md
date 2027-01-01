# Alpine Erosion

> **Archived. Development continues in [Alpine Landscape](https://github.com/hannasdev/alpine-landscape).**
>
> [Download Alpine Landscape](https://github.com/hannasdev/alpine-landscape/releases/latest) for all 15 erosion layers and the optional mountain generator. To use your own terrain, select the grid in Object Mode and choose **3D Viewport → Sidebar → Alpine → Erode selected grid**. You can skip installing Alpine Erosion separately.
>
> The [standalone releases](https://github.com/hannasdev/alpine-erosion/releases) remain available. The instructions below cover the final standalone version.

Shape distant mountain ranges in Blender with 15 adjustable terrain layers. Trace runoff from small tributaries into broad valley outlets, expose resistant rock beds and refine the summit silhouette. The extension works on an existing terrain grid and stores its changes in relative shape keys.

## Install

1. Download [alpine_erosion-0.11.1.zip](https://github.com/hannasdev/alpine-erosion/releases/download/v0.11.1/alpine_erosion-0.11.1.zip) and leave it zipped.
2. In Blender 5.2 or newer, open **Preferences → Get Extensions**, open the menu and choose **Install from Disk**. Select the release ZIP.
3. In Object Mode select a terrain mesh and choose **Object → Alpine Erosion** or search with F3.

## Prepare a ridge

Start with a subdivided grid. Use at least 17 vertices in each direction and keep the grid as unbroken quads. Raise the middle rows into a mountain range using proportional editing along local Z. A flat grid stays flat.

- Run the ridge along local X. Each X column needs the same vertex count with distinct, ordered Y positions.
- Use a single-user mesh with relative shape keys. Apply any subdivision you want the tool to use before running it.
- Try a 5,000-unit-wide ridge with the valley floor at local Z = 0. Start with a moderate grid resolution to check the silhouette. Dense terrain takes more time and memory.

## Work with the layers

Run the operator, then open **Object Data Properties → Shape Keys**. Move a slider to inspect a layer or set it to zero to hide it. Regenerating recalculates the generated keys from Basis and resets their weights to the operator settings. Keep hand edits on a separate copy.

| Feature | Layers |
| --- | --- |
| Drainage | Broad valleys, Fine gullies, Main channels, Tributaries |
| Channel shape | Bank facets, Downstream width, Valley outlets |
| Rock structure | Resistant beds, Fracture planes |
| Ridge profile | Triangular spurs, Joining ridges, Summit directions, Angular crest |
| Low ground | Valley transition, Valley rolls |

Try **Summit directions** at 90% and **Angular crest** at 55%. To protect part of the terrain, enter the name of a vertex group in **Vertex group**. Zero weights protect the mesh. An optional **Crest group** overrides that mask for the skyline alone.

Use **Create matching valley floor** to add a child mesh that follows the Valley rolls slider. The operator also writes an AlpineDrainage point attribute for inspecting the flow network.

This is an artistic heightfield model designed for distant views. Some layers depend on the mix used during generation. Rebuild after major changes to recalculate those relationships. For close-up cliff faces see [Alpine Cliffs](https://github.com/hannasdev/alpine-cliffs).

## Build and test

Run from the repository root with Blender on your PATH. The smoke test creates a synthetic ridge and checks that two runs give identical geometry.

```sh
blender --command extension build --source-dir alpine_erosion
blender --command extension validate alpine_erosion-0.11.1.zip
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/smoke.py
```

## License

[GNU General Public License, version 3 or later](LICENSE) (GPL-3.0-or-later).
