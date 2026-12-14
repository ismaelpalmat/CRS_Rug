# Cross-Stitch Rug

A Blender 5.3 add-on that turns a pattern image into a cross-stitch rug you can drop straight into a render. Load a picture where every pixel is one stitch, set the size in centimetres, and it builds the rug with the wool, the stitched edge and the cloth physics already in place.

I build product scenes for a small shop and kept needing stitched rugs that hold up close. Modelling every little cross by hand wasn't going to happen, so I wrote this instead. It's a personal project and it's still growing.

## What you get

- **One pixel, one stitch.** Each cell of the image becomes a wool cross in that colour.
- **Wool that looks like wool.** Two strands per cross, with small variations in scale, rotation and position; each leg tapers into the corner holes and swells at the centre.
- **Three yarn gauges:** fine (around 3 mm), medium (around 5 mm) and chunky (around 8 mm). The panel suggests the ideal pattern resolution for the gauge you pick.
- **Pure colours.** *Clean Color Islands* strips the anti-aliased colours between islands and keeps up to 64 wool colours (16 by default).
- **Background handling.** Transparency is respected, and you can ignore a solid background colour.
- **A stitched edge:** overcast wool whip-stitch, a smooth cord, or none; in one colour or taken from the pattern's border.
- **Stiff cloth physics** with a stiffness slider, plus a *Freeze Pose* button that bakes the settled shape.
- **Stitch size worked out for you** and shown in cm and mm. Below 1.5 mm, *Create Rug* is disabled.
- **Everything procedural**, pattern included: the rug keeps working even if the add-on isn't installed.
- **Reads PNG, JPG, WebP, BMP, TGA and TIFF,** and packs the image into the .blend.

## Install

As an add-on: *Edit → Preferences → Add-ons → Install from Disk*, pick `CRS_Rug.py`, and enable it if it doesn't enable itself.

Or open the file in Blender's Text Editor and press *Run Script*; the panel stays until you close Blender.

## Use it

1. In the 3D Viewport, press **N** and open the **Rug** tab.
2. Hit **Load Pattern** and pick your image.
3. Set **Width (cm)**, **Length (cm)** and **Thickness (mm)**.
4. Pick a **Yarn Gauge**. The panel shows the ideal pattern resolution for it in pixels.
5. Keep **Clean Color Islands** on for anti-aliased artwork and set **Max Yarn Colors**. Choose the **Backing Color** too.
6. Choose the **Edge Binding**, the **Edge Color** (custom or from the pattern) and the edge stitch pitch.
7. Turn on **Simulate Physics (Stiff Cloth)** if you want the rug to settle onto a floor or furniture.
8. Hit **Create Rug**. It appears at the 3D cursor as a flat slab.
9. To simulate, play the timeline. When the rug is where you want it, hit **Freeze Pose (Apply Physics)**. Freezing before simulating bakes the flat starting shape; changing the size after freezing rebuilds the flat base.

The panel keeps showing the stitch size in cm and mm. Below 1.5 mm, the create button greys out and suggests fewer pixels or a bigger rug.

## About the pattern

Any image works, as long as each pixel is one stitch. Transparent pixels are skipped and white ones are stitched. If the pattern sits on a solid background colour, turn on **Ignore Background** and pick that colour.

For square stitches, the image's aspect ratio has to match the rug's; the panel gives you the ideal resolution.

## How it's built

It's a single Python file. Creating a rug stacks two modifiers on one mesh:

1. **Rug Physics** (Cloth) simulates the stiff fabric. You can switch it off from the panel.
2. **Rug Embroidery** (Geometry Nodes) reads the deformed mesh, instances one cross per cell and builds the edge.

Two procedural materials, *Rug Wool Stitch* and *Rug Canvas Backing*. No external texture files anywhere; everything lives in the .blend.

## Files

| Path | What it is |
|---|---|
| `CRS_Rug.py` | The add-on, in one file |
| `tests/` | Automatic geometry check |
| `patterns/` | Example patterns |
| `LICENSE` | GPL-2.0-or-later |

## License

GPL-2.0-or-later. Blender's Python API is GPL, so an add-on that uses it has to stay GPL-compatible.
