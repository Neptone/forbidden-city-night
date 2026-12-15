# Historical basis and assumptions

This scene reconstructs the Forbidden City (紫禁城) and its southern approach as they
stood on the night of the Lantern Festival, 崇禎十七年正月十五 (22 February 1644). That
was the last Lantern Festival before the palace burned.

## Timeline the scene is anchored to

| Date | Event | What it means for the model |
|---|---|---|
| 1420 | Yongle completes the palace. | Overall plan, axis and wall circuit. |
| 1465 | 承天門 rebuilt as a nine-bay, double-eave 歇山 gate tower. | 承天門 form (it burned in 1644; the Qing rebuilt it in 1651 as 天安門). |
| 1557 / 1562 | The three great halls burn and are rebuilt; renamed 皇極殿 / 中極殿 / 建極殿 in 1562. | Ming hall names used throughout (plaques too). |
| 1597 | The three great halls burn again. | — |
| 1627 | Tianqi completes the rebuilding of the three halls. | State of the outer court in 1644. |
| 22 Feb 1644 | Lantern Festival (full moon). | Moon, lanterns, 鳌山, officials. |
| 25 Apr 1644 | Li Zicheng takes Beijing; the Chongzhen Emperor dies on 萬歲山. | — |
| 3–4 Jun 1644 | Li Zicheng enthrones himself in 武英殿, then withdraws and sets the palace on fire. | "The 1644 damage" the brief refers to. The model shows the palace before it. |

The moon is placed for about 21:30 Beijing time on the 15th of the first month: a full
moon high in the south-east (azimuth 128°, elevation 38°; `fc/env.py`).

## Names: Ming forms used in the model (Qing / modern name in brackets)

- Outer court
  - 皇極殿 (太和殿), 中極殿 (中和殿), 建極殿 (保和殿)
  - 皇極門 (太和門), flanked by 弘政門 / 宣治門
  - 會極門 / 歸極門 (協和門 / 熙和門)
  - 文昭閣 / 武成閣 (體仁閣 / 弘義閣)
- Inner court
  - 乾清門, 乾清宮, 交泰殿, 坤寧宮, 坤寧門
- North
  - 宮後苑 (御花園), 欽安殿
  - 玄武門 (神武門; renamed under Kangxi for the taboo on 玄)
  - 萬歲山 (景山)
- South
  - 午門, 端門, 承天門 (天安門), 大明門 (大清門 / 中華門, demolished in the 1950s)
  - 千步廊, 正陽門

## Where the Ming palace differs from today's (Qing) buildings, and what the model does

| Element | Ming 1644 (as modelled) | Today |
|---|---|---|
| 三大殿 | Ming names, 1627 rebuild. 皇極殿 is nine bays, double-eave 庑殿, on the 8.13 m three-tier 三台 (土-shaped plan). | 太和殿 is the 1695–97 Qing rebuild (11 bays × 5, 64 × 37 m). |
| 坤寧宮 | Empress's residence with a central door, symmetrical. | Converted by the Qing to a shamanic hall with an off-centre door. |
| 承天門 / 大明門 / 千步廊 | Present, in their Ming forms. The 千步廊 is the long double gallery lining the T-shaped 天街 square. | 天安門 rebuilt in 1651; 大明門 and the 千步廊 are gone. |
| 萬歲山 | Wooded hill, no summit pavilions. The five pavilions are Qianlong additions (1751). | 景山 with five pavilions. |
| Painted beams | Gilt dragon paintings with 箍頭, 盒子 and Σ-shaped 圭線光 on the main halls. Ming 旋子彩畫 (金線大點金, 一整二破 whirl flowers, dragon or brocade 枋心) elsewhere. | Mostly Qing 和璽 / 旋子 repaintings. |

## Sources consulted

### Paintings and images
- **《明憲宗元宵行樂圖》** (1485, National Museum of China). The Lantern Festival inside the Ming palace: the 鳌山 lantern mountain, tiers of lanterns, performers, court costume.
- **《北京宮城圖》** (Ming, attributed to 朱邦; British Museum). Ming view of the palace with 承天門 in the foreground.
- **《皇都積勝圖》** (late Ming, National Museum of China). Beijing streets around 大明門 and the 棋盤街 market.
- **《出警入蹕圖》** (Wanli period, National Palace Museum, Taipei). Ming guards (大漢將軍), officials, banners and lanterns in procession.

### Texts
- **劉若愚《酌中志》** (late-Ming eunuch memoir, Tianqi–Chongzhen years). Palace buildings, names and seasonal customs, including the 正月 lantern season.
- **《明史·輿服志》**. Official dress: 常服 robe colours by rank (1st–4th rank 緋 red, 5th–7th 青 blue, 8th–9th 綠 green), 烏紗帽, 補子 rank badges. The robe palette in `fc/people.py` follows this.
- **孫承澤《春明夢餘錄》** and **《日下舊聞考》**. Topography of Ming Beijing and the imperial city.

### Architecture and construction
- 梁思成《清式營造則例》 (1934) and the Qing 《工程做法》 (1734): bay and column proportions, 斗栱 modules, roof curves (舉架), ridge ornaments, 彩畫 layouts (箍頭 / 找頭 / 枋心, 一整二破).
- 傅熹年's studies of Ming palace planning (modular planning of the axis and courtyards).
- 于倬云 and 單士元 on the palace's architecture.
- Palace Museum survey figures for dimensions that survive unchanged:
  - palace wall 10 m;
  - moat (筒子河) 52 m wide;
  - 三台 8.13 m;
  - 午門 墩台 about 12 m;
  - overall palace 961 × 753 m.

## Assumptions and simplifications (honest list)

1. **Ming dimensions.** Exact Ming dimensions of most halls are not recorded. Where no Ming figure is known, bay widths and heights come from the surviving Qing buildings, adjusted for documented Ming differences (bay counts, roof types).
2. **鳌山 form.** The 鳌山 is an artistic reconstruction after the 1485 painting: pine-clad crags, tiers of lanterns, a summit pavilion.
   - Its placement in the 午門 forecourt follows the Ming custom of displaying lanterns at the 午門 for the court. The exact Chongzhen-era siting is not documented.
3. **The city.** The inner city (hutong courtyard blocks) is procedural. It gives correct density and scale for aerial shots; it is not a lot-by-lot reconstruction. The 皇城 wall, its gates, 太廟, 社稷壇 and 正陽門 are placed at their approximate real positions.
4. **Lighting.** Lantern counts and colours are a festival dressing, not an inventory. Windows are lit warmly but unevenly, and the outer court is kept dark: it was not inhabited at night.
5. **People.** Generic Ming officials in 常服, 大漢將軍 guards and lantern-carrying eunuchs, placed to give scale and life.
6. **Weather.** Clear, cold and windless, with frost on the paving and the moat frozen and snow-dusted, as usual in Beijing in late February.
