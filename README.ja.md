# mjaerohydro

[English](README.md)

[MuJoCo](https://mujoco.org) 上のロボットに、翼の空気力・浮力・水の抵抗を加えるための Python パッケージです。
多数の環境をまとめて計算できます。

- **翼・フィン**: Khan and Nahon (2015) による揚力・抗力・失速のモデル。1 枚の面としても、翼幅方向の翼素
  （blade element）に分けても計算できます。翼素に分けた翼は揚力線（Prandtl）として解き、吹き下ろし、
  翼端に向かう揚力の減少、誘導抗力がそこから出てきます。非定常効果（Wagner の遅れ、付加質量）も扱えます。
  媒質は空気・水・水面の位置による自動切り替えから選べます。
- **浮く・沈む**: geom を 8 個のボクセルに分け、それぞれが水に浸かった分だけ押し上げます。
  水面は平らな水面と波のどちらも使え、風と水流も与えられます。
- **水の抵抗**: 摩擦抵抗（ITTC 1957）、圧力抵抗・吸引抵抗、スラミング、水面より上の部分にかかる空気抵抗。
- **バッチ計算**: すべての配列は先頭の次元が環境です。同じコードが numpy と torch（CPU / GPU）で動きます。

翼や浮体は、モデルが持っている site・geom・body の名前で指定します。MJCF に追加する要素はありません。
MuJoCo 組み込みの流体力（`<option density viscosity>` の楕円体モデル）とは別のもので、それを必要としません。
力はこのパッケージで計算し、`xfrc_applied` に書き込みます。

| 翼 | 水 |
|---|---|
| ![翼のあるグライダーと、翼のない同じ機体](docs/aero.gif) | ![密度の違う物体を水に落とす](docs/hydro.gif) |
| 高さ 30 m から水平に 12 m/s で投げたところ。翼あり（白）は 7 秒で 81 m 滑空してまだ高さ 23 m、翼なし（赤）は 3 秒で地面に落ちます。[examples/glider.py](examples/glider.py) | 水に対する密度が 0.3・0.6・0.9・2 の物体。軽いものほど高く浮き、最後のものは沈みます。浮いているものは 0.15 m/s の水流で流されます。[examples/floating.py](examples/floating.py) |

## 現状

| 部分 | 状態 |
|---|---|
| モデル本体（`aero.py`、`water.py`、`buoyancy.py`） | 同じモデルの C++ 実装と、空気力（揚力線を除く）は 1e-14、水（形状抗力を除く）は 1e-9 以内で一致 |
| 揚力線 | 理論と一致：楕円翼の揚力・吹き下ろし・誘導抗力が 2 % 以内、矩形翼が Glauert の値の 1 % 以内（翼素 48 個。6 個では 2 % と 3 %） |
| CPU 上の MuJoCo（`mujoco.py`） | 沈む・浮き上がる・惰行する・回る・流される物体が手計算どおりに動く（沈む立方体の速度が 1e-9 m/s 以内） |
| mjlab（`mjlab.py`） | **実験的：mjlab 本体では一度も動かしていません。** mjlab 1.6.0 のソースを読んで書いたもので、代役（後述）でのみ確認 |
| GPU | 未実行。CPU 上の torch では実行済み |

## インストール

```bash
git clone https://github.com/hijimasa/mjaerohydro && cd mjaerohydro
pip install -e .                     # numpy のみ
pip install -e ".[torch,mujoco,test]"
```

Python 3.10 以降が必要です。

## 使い方

```xml
<body name="glider" pos="0 0 20">
  <freejoint/>
  <geom name="hull" type="box" size="0.4 0.1 0.05" mass="2"/>
  <site name="wing" pos="0.05 0 0.03"/>            <!-- x: 翼弦（前）、y: 翼幅（左）、z: 法線 -->
  <site name="tail" pos="-0.4 0 0.03" euler="0 12 0"/>   <!-- 12° 前下がり: 機首を上げる向きに働く -->
  <site name="fin" pos="-0.4 0 0.1" euler="90 0 0"/>
</body>
```

```python
import mujoco
from mjaerohydro import AIR, Float, Surface, Water
from mjaerohydro.mujoco import MujocoFluids

model = mujoco.MjModel.from_xml_path("glider.xml")
data = mujoco.MjData(model)
fluids = MujocoFluids(
    model,
    surfaces=[Surface(site="wing", chord=0.3, span=1.6, zero_lift_aoa=-3.0, fluid_medium=AIR),
              Surface(site="tail", chord=0.15, span=0.5, fluid_medium=AIR),
              Surface(site="fin", chord=0.15, span=0.3, fluid_medium=AIR)],
    floats=[Float(geom="hull", density=0.4, hydrodynamic=True)],
    water=Water(0.0), wind=(3.0, 0.0, 0.0), current=(0.2, 0.0, 0.0))
print(fluids.notes)             # 除外されたものと、その理由

data.qvel[0] = 10.0             # 水平に 10 m/s で投げる
mujoco.mj_forward(model, data)
for _ in range(10000):
    fluids.apply(data)          # 毎回 mj_step の前に呼ぶ：xfrc_applied に加える（前回加えた分は取り除く）
    mujoco.mj_step(model, data)
```

この例の機体は高さ 20 m から 130 m ほど滑空し、着水して浮かびます。

### `Surface`：翼・フィン

`site`・`geom`・`body` のいずれか 1 つに取り付けます。その座標系がそのまま翼の座標系になります
（x が前方で翼弦方向、y が左で翼幅方向、z が上で法線方向）。`origin_xyz` と `origin_quat` で、
そこからずらしたり回したりできます。

| | 既定値 | |
|---|---|---|
| `chord`、`span` | 1、1 | [m]。アスペクト比は span² / 面積（span / chord。翼素で `taper_ratio` を使う場合は span / 平均翼弦）。`auto_aspect_ratio=False` にすると `aspect_ratio` を使う |
| `lift_slope` | 6.28 | 翼型の揚力傾斜 [1/rad]。アスペクト比で補正される |
| `zero_lift_aoa` | 0 | ゼロ揚力角 [deg] |
| `stall_angle_high_air`、`_low_air`、`_high_water`、`_low_water` | 15、-15、12、-12 | 失速角 [deg] |
| `skin_friction_air`、`_water` | 0.02、0.01 | 表面摩擦係数 |
| `fluid_medium` | `AUTO` | `AIR`、`WATER`、または `AUTO`（翼が水面下にどれだけあるかで決める） |
| `air_density`、`water_density` | 1.225、1027 | [kg/m3] |
| `flap_fraction`、`max_flap_angle` | 0、50 | 翼弦に占めるフラップの割合。`fluids.fluids.set_flap_angle(ラジアン)` で動かす |
| `num_elements` | 1 | 2 以上で翼幅方向の翼素に分け、それぞれの位置の流れで計算する（ロールする翼には減衰がかかり、ヨーする翼はロールする） |
| `induced_velocity_model` | `PRANDTL` | 翼素の誘導速度。`PRANDTL`：揚力線。翼用（site は翼幅の中央に置く）。`SIMPLE_WAKE`：同じ揚力線で、吹き下ろしが 0.15 s 遅れる。`NONE`：吹き下ろしなし。揚力傾斜は 1 枚の面と同じ有限翼の値。`MOMENTUM`：運動量理論。ロータ用 |
| `taper_ratio`、`twist_root`、`twist_tip` | 1、0、0 | 翼素のテーパ比とねじり [deg] |
| `enable_unsteady_effects` | `False` | 関連：`enable_wagner_lag`、`wagner_time_constant`、`enable_added_mass`、`added_mass_coefficient` |

### `Float`：浮く・沈む形状

形状は、名前を指定した `geom`、または指定した `body` の最初の geom のものです。
box・sphere・cylinder・mesh が使えます。完全に水没したときに押しのける体積は次のように決まります。

| `mode` | |
|---|---|
| `FROM_DENSITY`（既定） | body の質量 / (1000 × `density`)。`density` は水に対する body の密度で、1 なら浮きも沈みもしない |
| `FROM_GEOMETRY` | geom 自身の体積 |
| `EXPLICIT` | `explicit_volume` [m3] |

力を受けるのは、その geom が付いている body と、そこに固定された body です。水中では、面に水の圧力がかかります：
向かい合う面（面積 A）ごとに、水に対する動きのうち面に垂直な成分 u_n に対して 1/2 ρ cd A |u_n| u_n が
面の法線方向に働きます（箱とメッシュは 3 軸、円柱は軸方向と横方向、球は動きの向き）。形状を 8 つの部分に分け、
それぞれの水没した割合とその場所の速度で計算するので、回転も止められ、水から出ている部分には働かず、
進行方向に対して傾いた底面には揚力が生じます。cd は箱 1.05、球 0.47、円柱は軸方向 0.82・横方向 1.17、
メッシュ 1 で、`drag_coefficient=` で指定もできます（流線形の船体なら 0.1 以下）。

物体は水も連れて動きます（付加質量）：形状の体積に、その寸法の楕円体の係数を掛けた量（球と立方体は体積の半分、
長い円柱の横方向は体積そのもの）で、水没した割合に比例します。この水は物体が加速するときに引き止め、
物体がより深く沈むときには物体の動きを分け与えられます。これが着水時のスラミングで、質量 m の物体の速度は
m / (m + m_a) になります。水から出るときに押し出されることはありません。

`hydrodynamic=True` で水の摩擦（ITTC 1957）と空気抵抗が加わり、`hydro=Hydro(...)` で
`air_resistance_coefficient` と `enable_viscous_resistance` / `_air_resistance` を指定します。

### `Water`、風、水流

`Water(level, Waves(...), Extent(...))` で水面を作ります。波は原点のまわりに並んだ 100 m 四方の格子で、
格子の頂点が上下します（`Waves(height=0.2, speed=1.0, noise_strength=0.1)`）。`Waves(enabled=False)` で
平らな水面になります。既定では水は幅 1000 m・深さ 8 m の箱で、その中に届いたものだけが水中として扱われます。
`Extent(bounded=False)` にすると、横にも底にも限りのない水になります。

`wind` と `current` は空気と水そのものの速度 [m/s] で、場所によらず一様です。
`fluids.fluids.wind`、`.current`、`.water` はいつでも書き換えられます。

### `Settings`

| | 既定値 | |
|---|---|---|
| `aerodynamics_dt`、`hydrodynamics_dt` | 0.02 | [s] 空気力と水の抵抗を計算し直す間隔。その間は値を保持する。浮力は毎ステップ計算する |
| `aerodynamics_implicit` | `True` | 翼の力を、保持する時間のあいだの平均値にする（その力で機体が動くことを織り込む。下記）。`False` はその瞬間の力をそのまま使う。計算量は 1/8 で空気中なら同等だが、水中では破綻する |
| `water_density` | 1.0 | 浮力に使う水の密度（真水に対する比） |

## 多数の環境

`RobotFluids` は、シミュレータに依存しない同じ計算です。body の状態を MuJoCo と同じ名前の配列
（`xpos`、`xmat`、`xipos`、`ximat`、`subtree_com`、`cvel`、先頭の次元が環境）で受け取り、
`xfrc_applied` に入れる `(num_envs, nbody, 6)` を返します。`mujoco.build()` がモデルから作ります。

```python
import torch
from mjaerohydro import TorchBackend
from mjaerohydro.mujoco import build

backend = TorchBackend("cuda", torch.float32)     # 状態も同じデバイス・同じ dtype にする
fluids, notes = build(model, surfaces, floats, num_envs=4096, backend=backend, water=Water(0.0))
wrench = fluids.wrench(state, time)      # 毎ステップの前に 1 回
fluids.reset(env_ids)                    # 環境をやり直すとき
```

環境ごとに変えられるのは、状態・時刻・風・水流・水位です。質量と形状は全環境で共通です。

### mjlab（実験的）

```python
from mjaerohydro.mjlab import fluid_events
cfg.events.update(fluid_events(entity="robot", surfaces=[...], floats=[...], water=Water(0.0)))
```

名前はエンティティ内の名前で指定します（`"robot/wing"` ではなく `"wing"`）。

mjlab 本体では一度も動かしていません。mjlab をインストールできない計算機で書いたためです。
確認できているのは、mjlab の `Simulation` の代役（MuJoCo 自身の状態を torch のテンソルとして持たせたもの、
3 環境、途中で 1 回リセット）の上での `MjlabFluids` で、力は倍精度で CPU 側と 4e-7 以内で一致します。
mjlab は単精度で動くので、その場合の差はボートで力の 1e-3、グライダーで 3e-5 まででした。
確認できていないのは、mjlab 自体の名前の使い方と、`"step"` モードのイベントが正しい置き場所かどうかです。
最初に動かすときには、何か直す必要が出ると考えてください。

mjlab の仕組み上、力は環境の 1 ステップに 1 回だけ計算され、その間の物理ステップでは同じ値が使われます。
浮力も同様です（軽い物体は上下動が大きくなることがあります）。また、同じ body に対して他の項が
`xfrc_applied` に書いた値は上書きされます。データはシミュレーションが持っている値をそのまま使うので、
1 ステップ前の値ではなく、その時点の値（`forward()` の後）にしておいてください。

## 知っておくとよいこと

- 浮体を減速させるのは、面にかかる水の圧力と、深く沈むたびに水に渡す運動量です。水面で上下に揺れる物体は
  ゆっくりとしか止まりません（0.3 m から落とした立方体は 10 秒後に 1.5 cm、30 秒後に 2 mm 揺れています）。
  この動きの大半を持ち去るはずの造波はモデル化していません。
- 連れて動く水の量は、形状の寸法の楕円体の係数に形状の体積を掛けたものです。立方体は体積の半分
  （実測は約 0.7）、薄い正方形板は辺の 3 乗の 0.64 倍（同 0.45）になります。作用点は水没部分の中心で、
  細長い物体が自身の中心まわりに回るときに連れる水は含みません。スラミングは形状が沈みきるまでの時間に
  ならして働きます（平らな底が平らな水面を打つ実際の衝撃はより強く短いが、失う運動量は同じ）。
- 面の圧力は、面に垂直に当たる速度の 2 乗に比例します。辺を前にして進む立方体の抗力係数は 0.74
  （実測 0.80）で、進行方向に小さな角度で傾いた平らな底面の揚力は、滑走艇の揚力（角度そのものに比例）より
  小さく出ます。
- 水の圧力と連れて動く水は、それ自身と他の力のもとでステップの終わりに物体が持つ動きに対する値です。
  動かす水よりずっと軽い物体も、1 ステップのうちに止まるだけで、押し返されることはありません。
- 1 環境の計算時間は、1000 環境とあまり変わりません。翼 4 枚（うち 1 枚は翼素 6 個）の力の計算 1 回が、
  numpy でロボット 1 台なら 9 ms、4096 環境なら 1.3 s です（torch の単精度で 0.5 s、ノート PC の CPU）。
  この計算は `aerodynamics_dt` ごと（既定では 10 ステップに 1 回）に行います。
  `aerodynamics_implicit=False` なら順に 1.4 ms、0.15 s、0.07 s です。
- 水の抵抗は、ボクセルの運動方向と水面の法線のなす角の余弦の平方根を使います。ボクセルが上昇から下降に
  変わるところでは、最後の桁の違いに敏感です。これはモデルの性質です。
- 水の密度は空気の 800 倍です。水中の翼の力は軽い機体を 1 ms 以内に止めるほど大きく、ステップ先頭の
  値のまま保持すると、機体を入ったときの何倍もの速度で水から弾き出します。そこで保持する力は、その
  瞬間の値ではなく、保持する時間のあいだの平均値にしています。機体の運動に対する力の変化を求め
  （運動を少し変えて 6 回余分に計算します）、その力とそれ以外の力のもとで機体がその時間にどう動くかを
  解いて平均を取ります。釣り合っている機体では、その瞬間の力と同じになります。15 m/s で水に投げ込んだ
  グライダーは、時間刻み 2 ms（`aerodynamics_dt=0.002`）で、0.01 ms 刻みの結果と 3 % 以内で同じ減速を
  します。力の計算を 20 ms ごとにしても安定ですが、突入の瞬間を表すには粗すぎます（0.2 秒後の速度が
  6 m/s のところ 2 m/s）。
- `MujocoFluids` は、力を計算する前に `qpos` と `qvel` から body の位置と速度を計算し直します
  （`mj_step` の後のデータに残っているのは 1 ステップ前の値です）。`fresh=False` でデータをそのまま使います。
- capsule と ellipsoid は `Float` にできません（理由を `notes` に出して除外します）。
- 誘導速度なし（`NONE`）の翼素の翼は、1 枚の面の翼を翼幅方向に切ったものです。同じ平板モデルを使い、
  翼全体の揚力から生じる抗力を係数に含み、揚力は揚力線と同じ分布で翼素に配り、翼幅方向の差は吹き下ろしで
  均される分を除いて使います。1 枚の面では表せないもの（翼端に向かって細くなる翼弦、ねじり、非定常効果）
  のためのモデルです。ねじりについても、各翼素は揚力線で残る分だけを受けます。翼幅全体で同じねじりは
  そのまま効き、翼端に向かう捩り下げは、翼端では小さく、中央にも一部が現れます。ねじりのある翼や翼弦が
  半分まで細くなる翼の揚力は、揚力線の翼と同じ比率で一致します（平板モデルの有限翼の揚力傾斜が揚力線より
  3 % 小さい分だけ、どの場合も小さくなります）。
- 1 枚の面の翼と、翼素＋`PRANDTL` の翼は、別のモデルです。1 枚の面は Khan and Nahon の薄い平板で、有限翼の
  揚力傾斜をアスペクト比の式から求め、力は板に垂直にかかります。そのため失速前の抗力はおよそ
  CL·tan(α) になります。翼素＋`PRANDTL` は、翼型断面（抗力は摩擦に 0.01·α² を足したもの）を揚力線に
  並べたもので、吹き下ろしと誘導抗力は揚力線から出てきます。失速前の揚力は両者で数 % 以内で一致
  しますが、抗力は平板のほうが大きくなります（アスペクト比 6、迎角 10° で CD 0.12 に対して 0.05）。
  失速後はどちらも同じ平板になります（流れに正対して CD 1.2）。翼素は 6 個で十分です。
- 1 枚の面の翼が回転しているときは、翼幅方向の 6 か所それぞれで、そこに当たる流れを使って力を求めます。
  飛行中のロールには揚力線の翼と同じ抵抗がかかります（0.3 m × 1.6 m、12 m/s、0.5 rad/s で 1.12 N·m。
  翼素 24 個では 1.13 N·m）。静止した流体の中で回る板には、各位置の抗力がかかります。法線まわりに
  旋回すると、速く進む側の揚力が増えて翼がロールします。この量も揚力線の翼と 2 % 以内で一致します。
  揚力を翼幅方向に揚力線と同じ分布（翼端ほど小さい）で配り、左右の差は吹き下ろしで均される分を
  除いて使っているためです。
- 翼幅まわりの回転（ピッチ）には、1 枚の面でも翼素でも、流れが付着している間は薄翼理論どおりの抵抗が
  かかります。揚力は翼弦の 3/4 の位置の流れで決まり、そこに ρπ(c/2)²·U·（角速度）の力が加わります
  （1/4 翼弦まわりでは、教科書の π/8·ρU c³·（角速度）のモーメントになります）。流れが剥がれた後は、
  翼弦上の各位置がそこを横切る流れに押されます。静止した空気の中で翼弦の中央まわりに回る板には、
  翼幅 1 m あたり ρ·cd·（角速度）²·c⁴/64 のモーメントがかかります。
- 翼素に分けた翼の揚力は、流れが付着している間は 1/4 翼弦（site の位置）にかかります。1 枚の面の翼は
  Khan and Nahon の平板で、揚力はそこから翼弦の 0.075 だけ後ろにかかります。どちらにも、揚力がなくても
  働く翼型断面自身のモーメントが加わります。キャンバーの分は `zero_lift_aoa`（ラジアン）の π/2 倍で
  （−2.08° なら −0.057。NACA 2412 は −0.053）、フラップの分は薄翼理論の値です。これは機首を下げる
  向きに働くので、キャンバーのある翼には下向きの力を出す尾翼が必要です（上の例では尾翼を 12° 前下がりに
  取り付けています）。
- 揚力線はアスペクト比 3 以上の翼のためのものです。翼素は吹き下ろしの中で自分の失速角で失速するので、
  翼素に分けた翼は 1 枚の面より数度遅れて失速します。
- 付加質量（`enable_unsteady_effects`、翼素に分けた翼）は薄い平板のものです。翼弦を直径とする円柱の
  分の流体が、板の法線方向の流速の変化に逆らう力として、翼弦の中央にかかります。水中ではフィンの
  質量よりずっと大きくなります（0.2 m × 0.5 m で 16 kg）。そのため、前のステップの速度変化から求めた
  力としてではなく、翼が付いている body の質量と慣性に（翼の位置で）加わるものとして、上の力の計算の
  中で扱います。機体に加えるのは、その水が加速に逆らう力です。（`aerodynamics_implicit=False` では
  body の質量で緩めた力として扱うので、重心から遠い翼は機体を回転させて発散することがあります。）
- 力を抑え込む処理はありません（速度の上限も平滑化もありません）。風の中に 25 m/s で回転させながら
  投げた機体は、物理の時間刻み 2 ms で安定しています。水に投げ込んだ 12 通りも同じです。
- `MOMENTUM`（ロータ）は、移植元の C++ との一致以外には検証していません。

## 例

```bash
python3 examples/glider.py                                   # グライダーの位置を表示
python3 examples/floating.py
MUJOCO_GL=egl python3 examples/glider.py --gif docs/aero.gif # 上の動画を作る（Pillow が必要）
MUJOCO_GL=egl python3 examples/floating.py --gif docs/hydro.gif
```

## テスト

`python3 -m pytest -q` で実行します。何を何と比べているかは [tests/README.md](tests/README.md) にあります。

## ライセンス

Apache-2.0、Copyright 2026 Masaaki Hijikata (hijimasa)。モデルは先行する著作物の移植で、
それらとそのライセンスは [NOTICE](NOTICE) に記載しています。
