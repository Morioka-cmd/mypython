import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

# ==============================
# 1. コンター図を描きたい関数を指定
# ==============================
def func(x, y):
    """任意の2変数関数をここに定義する"""
    return np.sin(x) * np.cos(y)


# ==============================
# 2. 描画範囲・解像度の設定
# ==============================
x_min, x_max = -100, 100
y_min, y_max = -50, 50
n_points = 300  # 分割数（大きいほど滑らかになる）

x = np.linspace(x_min, x_max, n_points)
y = np.linspace(y_min, y_max, n_points)
X, Y = np.meshgrid(x, y)
Z = func(X, Y)


# ==============================
# 3. コンターの上下限・色の設定
# ==============================
# コンターの値の上下限（Noneにすると Z の最小値・最大値を自動使用）
vmin = -0.02155
vmax = 0.02

# # --- 色の設定方法は以下の2通りから選択 ---
#
# (A) 既存のカラーマップ名を使う場合（例: "viridis", "jet", "coolwarm" など）
#     連続的なカラーマップの中からレンジ数に応じて自動的に色を抽出する
#     ※ n_levels はこのモード(use_named_colormap = True)のときのみ有効
use_named_colormap = False
colormap_name = "viridis"
n_levels = 10  # レンジ（区分）の数 ※ use_named_colormap = False の場合は無視される
 
# (B) 各レンジに使う色を個別に指定する場合
#     use_named_colormap = False にして、range_colors に色番号 or カラーコードのリストを指定する
#     リストの要素数が区分の数になる（例: 5色なら5区分）
 
# 実際に各レンジに使用する色を、COLOR_TABLE の番号で指定する
# （リストの要素数がそのまま区分数になる）
#
# ※ 添付画像のカラーバーに合わせた設定例
#    カラーバーは「下＝低い値（青）」→「上＝高い値（赤）」の虹色配置
#    range_colors は levels の低い方から高い方の順で指定する（下→上に対応）
range_colors = [
    "#0000FF",  # 最下段（最小値側）: 青
    "#00BFFF",  # 水色
    "#00FFFF",  # シアン
    "#00FF7F",  # 黄緑寄りの緑
    "#7FFF00",  # 黄緑
    "#FFFF00",  # 黄
    "#FFA500",  # オレンジ
    "#FF0000",  # 最上段（最大値側）: 赤
]
 
# COLOR_TABLE の番号から選ぶ場合は、以下のように書き換える
# range_color_indices = [1, 3, 6, 12, 14, 16, 21, 26]
# range_colors = [COLOR_TABLE[i] for i in range_color_indices]
 
if use_named_colormap:
    base_cmap = plt.get_cmap(colormap_name, n_levels)
    cmap = ListedColormap(base_cmap(np.linspace(0, 1, n_levels)))
else:
    # range_colors の色数がそのまま区分数(n_levels)になる
    cmap = ListedColormap(range_colors)
    n_levels = len(range_colors)
 
# レンジの境界値を等間隔に設定
levels = np.linspace(vmin, vmax, n_levels + 1)
norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)
 
 
# ==============================
# 4. コンター図の作成（等高線なし・塗りつぶしのみ）
# ==============================
fig, ax = plt.subplots(figsize=(7, 6))
 
contourf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, norm=norm, extend="both")
cbar = fig.colorbar(contourf, ax=ax, ticks=levels)
cbar.set_label("f(x, y)")
 
ax.set_xlabel("x")
ax.set_ylabel("y")
 
# --- タイトルの表示切り替え ---
show_title = False  # True: タイトルを表示 / False: タイトルを非表示
if show_title:
    ax.set_title("Contour plot of f(x, y) = sin(x) * cos(y)")
 
ax.set_aspect("equal")
 
# --- 目盛り間隔の設定 ---
x_tick_interval = 25  # x軸の目盛り間隔
y_tick_interval = 25  # y軸の目盛り間隔
 
ax.set_xticks(np.arange(x_min, x_max + x_tick_interval, x_tick_interval))
ax.set_yticks(np.arange(y_min, y_max + y_tick_interval, y_tick_interval))
 
# --- 目盛り線（ティックマーク）の表示設定 ---
# tick_length: 目盛り線の長さ（0にすると目盛り線を非表示、数値ラベルは表示したまま）
# tick_label_pad: 軸と目盛り数値ラベルとの距離（大きくすると数値が軸から離れる）
tick_length = 0
tick_label_pad = 10
 
ax.tick_params(axis="both", length=tick_length, pad=tick_label_pad)
 
plt.tight_layout()
 
 
# ==============================
# 4. PNGとして保存
# ==============================
output_path = "contour_plot.png"
plt.savefig(output_path, dpi=300)
print(f"保存しました: {output_path}")
 
plt.close(fig)