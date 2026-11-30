# Forbidden City Night / 紫禁城 · 上元夜

A single-file Three.js scene of the Forbidden City at night, with palace lanterns hung between the buildings. Every model and texture is generated in code; the page loads no image or model files.

## Run it

Open `forbidden-city-night.html` in a browser. It loads Three.js 0.170 from the jsDelivr CDN, so it needs a network connection.

- **Drag**: rotate the view.
- **Scroll**: zoom.
- **Right-drag**: pan.
- **Buttons (bottom right)**: jump to fixed viewpoints.

## What is in the scene

- **The palace**: Meridian Gate, Hall of Supreme Harmony and the three great halls, the rear palaces, the six eastern and six western palaces, the corner towers, the moat and Jingshan hill.
- **South of the Meridian Gate**: Duan Gate, Chengtian Gate (Tiananmen) with the Outer Golden Water River and its five bridges, huabiao columns and Chang'an Avenue.
- **Either side of the imperial way**: the Imperial Ancestral Temple (Taimiao) to the east and the Altar of Land and Grain (Shejitan) to the west.

## Editing

- **Components**: each major object has its own `create*` function, such as `createHall`, `createGateTower`, `createTaimiao`, `createShejitan` and `createLanterns`.
- **Settings**: atmosphere, fog, lighting and quality are in `CONFIG` at the top of the script; materials are in `MAT`; the layout south of the Meridian Gate is in `SOUTH`.
- **Debugging**: in the browser console, `FC.components` lists every placed object by name.

## Screenshots

`forbidden-city-shots/` holds the nine fixed viewpoints.
