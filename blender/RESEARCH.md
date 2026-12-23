# Historical basis and assumptions

This scene reconstructs the Forbidden City (紫禁城) and its southern approach as they
stood on the night of the Lantern Festival, 崇禎十七年正月十五 (22 February 1644). That
was the last Lantern Festival before the palace burned.

## Timeline the scene is anchored to

| Date | Event | What it means for the model |
|---|---|---|
| 1420 | Yongle completes the palace. | Overall plan, axis and wall circuit. |
| 1465 | 承天門, burned in 1457, is rebuilt as a double-eave 歇山 gate tower. | 承天門 form. Accounts differ on whether the Ming tower had five bays or nine; the model uses five. It burned in 1644, and the Qing rebuilt it in 1651 as today's nine-bay 天安門. |
| 1557 / 1562 | The three great halls burn and are rebuilt; renamed 皇極殿 / 中極殿 / 建極殿 in 1562. | Ming hall names used throughout (plaques too). |
| 1597 | The three great halls burn again. | — |
| 1627 | Tianqi completes the rebuilding of the three halls. | State of the outer court in 1644. |
| 22 Feb 1644 | Lantern Festival (full moon). | Moon, lanterns, 鳌山, officials. |
| 25 Apr 1644 | Li Zicheng takes Beijing; the Chongzhen Emperor dies on 萬歲山. | — |
| 3–4 Jun 1644 | Li Zicheng enthrones himself in 武英殿, then withdraws and sets the palace on fire. | "The 1644 damage" the brief refers to. The model shows the palace before it. |

The film is one night, dusk to before dawn, under the full moon of the fifteenth. The moon is
keyed for each shot (`SKY` in `fc/shots.py`): in the east (azimuth 93–110°, 15–24° high) while the
camera travels up the axis from 正陽門 to 皇極殿, high in the south-south-east (150°, 32°) over the
three halls, in the south-west (232–248°, 24–27°) at 乾清宮 and in the garden, and low in the west
(281°, 18°) for the last view from 萬歲山. A February full moon at Beijing does rise north of east,
stand in the east two hours later and set in the west before dawn. The exact angles and brightness
were chosen for the light they give, and the middle of the night is lower than the real moon, which
passed about 60° up; they are not computed for a clock time.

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

## Buildings that no longer exist, added from an eyewitness

The eunuch 劉若愚 entered the palace in 1601 and wrote 《酌中志》 around 1629–41. Chapter 17
(大內規制紀略) walks through the palace building by building. He arrived after the fire of 1597,
so the three great halls he describes can only be the ones completed in 1627, which are the ones
in this model. The buildings below are in `fc/ming.py`.

"Certain" means the text says it stood there. In every case the size, bay count, roof form and
exact position are a reconstruction, fitted to the surviving terraces and courts.

| Building | What the text says | How sure |
|---|---|---|
| 穿堂, closed passages joining 皇極殿, 中極殿 and 建極殿 | 「南北連屬穿堂，上有滲金圓頂者，曰中極殿」 | Certain that they stood. Their form is a guess. |
| 雲臺門, on the terrace behind 建極殿 | 「殿後居中，高踞三纏白玉石闌杆之上，與乾清門相對者，雲臺門也」 | Certain. |
| 中左門 / 中右門, 後左門 / 後右門 | 「殿兩旁，東曰中左門，西曰中右門」; 「兩旁向後者，東曰後左門，西曰後右門…亦曰平臺」 | Certain. |
| 斜廊, sloping galleries from 皇極殿 down to 中左門 / 中右門 | Not in this text. A western 斜廊 carried the fire of 1679 to 太和殿; the rebuilding of 1695 put stepped fire walls in its place. | Strong inference: the 1679 hall kept the Ming layout. |
| 崇樓, towers at the corners of the gallery court | Not in this passage. Towers stand there today. | Likely. |
| 日精門 / 月華門 | 「殿左曰日精門，右曰月華門」 | Certain. |
| 昭仁殿 / 弘德殿, behind a gallery | 「殿東西有廊，廊後左曰昭仁殿，右曰宏德殿」 | Certain. |
| 穿堂 between 乾清宮, 交泰殿 and 坤寧宮 | 「再北則穿堂。居中圓殿曰交泰殿」 | Certain for the south passage, likely for the north one. |
| 文華殿 / 武英殿, front and rear halls in a walled court | 「向南者文華殿也。後殿匾曰…前殿匾曰…殿之側，有九五齋、臨保室、精一堂、恭默室」 | Certain for 文華殿; 武英殿 is mirrored. |
| 闕左門 / 闕右門 beside the 午門 forecourt | 「東曰闕左門…西曰闕右門」 | Certain. |
| 紅鋪, 36 guard huts between wall and moat | 「牆外周圍紅鋪三十六處…每更官軍提銅鈴巡之，而護城之河繞焉」 | Certain for the number. Their form and spacing are a guess. |
| 七層牌坊燈, a seven-storey lantern archway before 乾清宮 | 「上元之前，或於乾清宮丹陛上安七層牌坊燈，或壽皇殿安方圓鼇山燈，有高至十三層者」 | Certain that it was a custom, not that it was put up in 1644. Its look is a reconstruction. |

Two things in the same text that the model deliberately leaves out or reads one way:

- **Street lamps.** The long lanes once had oil lamps on stone bases with copper housings
  (「宮中各長街設有路燈，以石為座，銅為樓，銅絲為門壁」). 魏忠賢 had them all removed
  (「逆賢擅政，盡廢之」), and the text does not say they came back, so the lanes are dark.
- **The "round" halls.** The text calls 交泰殿 a 圓殿 with a gilt round top like 中極殿's. The model
  reads this as a gilt round finial on a square pyramidal roof, which is what survives. A truly
  round roof is possible.

## Sources consulted

### Paintings and images
- **《明憲宗元宵行樂圖》** (1485, National Museum of China). The Lantern Festival inside the Ming palace: the 鳌山 lantern mountain, tiers of lanterns, performers, court costume.
- **《北京宮城圖》** (Ming, attributed to 朱邦; British Museum). Ming view of the palace with 承天門 in the foreground.
- **《皇都積勝圖》** (late Ming, National Museum of China). Beijing streets around 大明門 and the 棋盤街 market.
- **《出警入蹕圖》** (Wanli period, National Palace Museum, Taipei). Ming guards (大漢將軍), officials, banners and lanterns in procession.

### Texts
- **劉若愚《酌中志》** (late-Ming eunuch memoir, Tianqi–Chongzhen years; [full text](https://zh.wikisource.org/wiki/酌中志)). Palace buildings, names and seasonal customs, including the 正月 lantern season.
- **《明史·輿服志》**. Official dress: 常服 robe colours by rank (1st–4th rank 緋 red, 5th–7th 青 blue, 8th–9th 綠 green), 烏紗帽, 補子 rank badges. The robe palette in `fc/people.py` follows this.
- **孫承澤《春明夢餘錄》** and **《日下舊聞考》**. Topography of Ming Beijing and the imperial city.

### Architecture and construction
- 梁思成《清式營造則例》 (1934) and the Qing 《工程做法》 (1734): bay and column proportions, 斗栱 modules, roof curves (舉架), ridge ornaments, 彩畫 layouts (箍頭 / 找頭 / 枋心, 一整二破).
- 傅熹年's studies of Ming palace planning (modular planning of the axis and courtyards).
- 于倬云 and 單士元 on the palace's architecture.
- On the 斜廊 and the fire of 1679: [The Paper](https://m.thepaper.cn/newsDetail_forward_8106202); on the rebuilding of 1695: [The Paper](https://m.thepaper.cn/baijiahao_16234598).
- On the size and spacing of the 1627 halls: [Sina](https://finance.sina.com.cn/tech/2020-12-11/doc-iiznezxs6285938.shtml).
- On the 紅鋪 as Ming guard lodges between wall and moat (abstract only): [Journal of Architectural History](https://www.jgcm.ac.cn/jah/article/doi/10.12329/20969368.2025.03006).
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
6. **Weather.** A clear, still night after a day's snowfall, the moat frozen over. Snow is an artistic choice: late February in Beijing can bring it, but no source was found for the weather of that night.
7. **Trodden snow.** The paths through the courts follow the gates and halls people would have used, and the watch's round outside the wall. They are invented to fit the plan.
