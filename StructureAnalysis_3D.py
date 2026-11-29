"""
3D骨組 静的増分解析（Pushover解析）
材料モデル：バイリニア（完全弾塑性）
集中塑性ヒンジモデル（端部ヒンジ）

【実装方針】
  全体6DOF/節点の3D剛性マトリクスを正しく組み立てる。
  
  局所座標系（標準定義）:
    局所x  : 要素軸（ni→nj）
    局所y  : 強軸の曲げ面内で材軸と直交（Izに対応するせん断方向）
    局所z  : 右手系を完成させる（ez = cross(ex,ey)）
  
  dof対応:
    局所[0]:u（軸），[1]:v（局所y方向せん断），[2]:w（局所z方向せん断）
    局所[3]:θx（ねじり），[4]:θy（局所y軸まわり，Iyに対応），[5]:θz（局所z軸まわり，Izに対応）
  
  ★柱（ex=[0,0,1]）: ey=[0,1,0](グローバルY), ez=[1,0,0](グローバルX→右手系でez=cross(ex,ey)=[0,0,1]x[0,1,0]=[-1,0,0]... )
    → 正しい右手系: ez = cross(ex,ey) = cross([0,0,1],[0,1,0]) = [0*0-1*1, 1*0-0*0, 0*1-0*0] = [-1,0,0]
    → 局所v（dof1）= ey方向=グローバルY → Izが局所z軸まわりに対応
    → これでは局所vがY変位に対応、X変位には無応答になってしまう

  ★正しい柱の設定: ey=[0,-1,0]とする（グローバル-Y）
    → ez = cross([0,0,1],[0,-1,0]) = [0*0-1*(-1), 1*0-0*0, 0*(-1)-0*0] = [1,0,0] = +X ✓
    → 局所v = -Y方向、局所w = +X方向
    → X変位はdof2(w)に対応、IyがX変位に効く → XZ面内の曲げがIy
    
  要するにどんな設定をしても，柱においてX変位(グローバル)に対応する曲げは
  必ずIyかIzの一方のみになる。Iz=Iyの場合は数値的に同じになる。
  
  本コードでは以下を採用:
    柱:  ey = [0,1,0](+Y), ez = cross(ex,ey) = [-1,0,0](-X)
         → X変位 → 局所w(dof2) → Iy で曲げ → モーメントはdof4,10
         → Y変位 → 局所v(dof1) → Iz で曲げ → モーメントはdof5,11
         → XZ面内解析では dof4,10 を使う
    X梁: ey = [0,0,1](+Z), ez = cross(ex,ey) = [0,1,0]x... 
         ex=[1,0,0], ey=[0,0,1]: ez=cross([1,0,0],[0,0,1])=[0*1-0*0,0*0-1*1,1*0-0*0]=[0,-1,0]=-Y
         → 鉛直変位Z → 局所v(dof1) → Iz → モーメントはdof5,11 ✓
    Y梁: ey = [0,0,1](+Z), ex=[0,1,0]:
         ez=cross([0,1,0],[0,0,1])=[1*1-0*0,0*0-0*1,0*0-1*0]=[1,0,0]=+X
         → 鉛直変位Z → 局所v(dof1) → Iz → モーメントはdof5,11 ✓
         
  つまり柱はXZ面内曲げ=dof4,10(Iy)、YZ面内曲げ=dof5,11(Iz)
  梁はいずれも鉛直面内曲げ=dof5,11(Iz)
  
  柱のXZ面内塑性ヒンジ判定: max(|M_dof4_i|,|M_dof4_j|) >= Mp
  これで全て統一して実装する。
"""

import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Meiryo'

OUTPUT_DIR = r"C:/mypython"

# ============================================================
# 1. 断面・材料パラメータ
# ============================================================
E     = 2.05e8
G     = 7.9e7

A_col  = 120e-4
Iz_col = 8000e-8
Iy_col = 8000e-8   # 正方形断面なので Iz=Iy
J_col  = 1.0e-4
Mp_col = 500.0

A_bm  = 100e-4
Iz_bm = 10000e-8
Iy_bm = 500e-8
J_bm  = 0.5e-4
Mp_bm = 400.0

# ============================================================
# 2. モデル定義
# ============================================================
Lx = [0.0, 5.0, 10.0]
Ly = [0.0, 6.0]
Lz = [0.0, 4.0, 8.0, 12.0]

nodes   = []
node_id = {}
nid = 0
for iz, z in enumerate(Lz):
    for iy, y in enumerate(Ly):
        for ix, x in enumerate(Lx):
            nodes.append((x, y, z))
            node_id[(ix, iy, iz)] = nid
            nid += 1

nn  = len(nodes)
ndof = nn * 6
nx, ny, nz = len(Lx), len(Ly), len(Lz)

elements = []
for iz in range(nz-1):
    for iy in range(ny):
        for ix in range(nx):
            elements.append((node_id[(ix,iy,iz)], node_id[(ix,iy,iz+1)], 'col'))
for iz in range(1,nz):
    for iy in range(ny):
        for ix in range(nx-1):
            elements.append((node_id[(ix,iy,iz)], node_id[(ix+1,iy,iz)], 'beam_x'))
for iz in range(1,nz):
    for iy in range(ny-1):
        for ix in range(nx):
            elements.append((node_id[(ix,iy,iz)], node_id[(ix,iy+1,iz)], 'beam_y'))
ne = len(elements)

# ============================================================
# 3. 局所剛性マトリクス（12×12）
# ============================================================
def local_stiffness(E, G, A, Iz, Iy, J, L):
    K = np.zeros((12,12))
    EA=E*A/L; EIz=E*Iz; EIy=E*Iy; GJ=G*J
    # 軸力
    K[0,0]=EA; K[0,6]=-EA; K[6,0]=-EA; K[6,6]=EA
    # ねじり
    K[3,3]=GJ/L; K[3,9]=-GJ/L; K[9,3]=-GJ/L; K[9,9]=GJ/L
    # Iz: v(1),θz(5) ↔ v(7),θz(11)
    c1=12*EIz/L**3; c2=6*EIz/L**2; c3=4*EIz/L; c4=2*EIz/L
    K[1,1]=c1;  K[1,5]=c2;  K[1,7]=-c1; K[1,11]=c2
    K[5,1]=c2;  K[5,5]=c3;  K[5,7]=-c2; K[5,11]=c4
    K[7,1]=-c1; K[7,5]=-c2; K[7,7]=c1;  K[7,11]=-c2
    K[11,1]=c2; K[11,5]=c4; K[11,7]=-c2;K[11,11]=c3
    # Iy: w(2),θy(4) ↔ w(8),θy(10)
    d1=12*EIy/L**3; d2=6*EIy/L**2; d3=4*EIy/L; d4=2*EIy/L
    K[2,2]=d1;  K[2,4]=-d2; K[2,8]=-d1; K[2,10]=-d2
    K[4,2]=-d2; K[4,4]=d3;  K[4,8]=d2;  K[4,10]=d4
    K[8,2]=-d1; K[8,4]=d2;  K[8,8]=d1;  K[8,10]=d2
    K[10,2]=-d2;K[10,4]=d4; K[10,8]=d2; K[10,10]=d3
    return K

# ============================================================
# 4. 局所座標系と変換マトリクス
# ============================================================
def get_local_system(ni_c, nj_c, etype):
    """
    局所座標系を定義し，変換マトリクスTと要素長Lを返す。
    
    採用する局所座標系:
      柱  (ex=+Z): ey=+Y, ez=cross(+Z,+Y)=-X
        → グローバルX変位 → 局所w(dof2) → Iy → モーメントdof4,10（XZ面内）
        → グローバルY変位 → 局所v(dof1) → Iz → モーメントdof5,11（YZ面内）
      X梁 (ex=+X): ey=+Z, ez=cross(+X,+Z)=-Y
        → グローバルZ変位 → 局所v(dof1) → Iz → モーメントdof5,11（XZ面内）✓
      Y梁 (ex=+Y): ey=+Z, ez=cross(+Y,+Z)=+X
        → グローバルZ変位 → 局所v(dof1) → Iz → モーメントdof5,11（YZ面内）✓
    
    【強軸モーメントの取り出し方】
      柱:     XZ面内曲げ = dof4(θy)  使用するI = Iy_col
               YZ面内曲げ = dof5(θz)  使用するI = Iz_col  
               → 塑性ヒンジ判定には両方を考慮（X方向荷重ではXZ面内が支配）
      X梁,Y梁: dof5(θz)  使用するI = Iz_bm
    """
    dx = np.array(nj_c) - np.array(ni_c)
    L  = np.linalg.norm(dx)
    ex = dx / L

    GX=np.array([1.,0.,0.]); GY=np.array([0.,1.,0.]); GZ=np.array([0.,0.,1.])

    if 'col' in etype:
        ey = GY.copy()                 # +Y
    elif 'beam_x' in etype:
        ey = GZ.copy()                 # +Z
    else:  # beam_y
        ey = GZ.copy()                 # +Z

    ez = np.cross(ex, ey)
    n  = np.linalg.norm(ez)
    if n < 1e-10:
        ez = GX.copy()
    else:
        ez /= n

    R3 = np.array([ex, ey, ez])       # 3×3 変換マトリクス
    T  = np.zeros((12,12))
    for i in range(4):
        T[3*i:3*i+3, 3*i:3*i+3] = R3
    return T, L, ex, ey, ez

# ============================================================
# 5. 全体剛性マトリクス
# ============================================================
def assemble(nodes, elements, hinge_factors):
    K_g = np.zeros((ndof, ndof))
    for eid, (ni, nj, etype) in enumerate(elements):
        T, L, ex, ey, ez = get_local_system(nodes[ni], nodes[nj], etype)
        if 'col' in etype:
            A_e,Iz_e,Iy_e,J_e = A_col,Iz_col,Iy_col,J_col
        else:
            A_e,Iz_e,Iy_e,J_e = A_bm, Iz_bm, Iy_bm, J_bm

        Kl = local_stiffness(E, G, A_e, Iz_e, Iy_e, J_e, L)
        ai, aj = hinge_factors[eid]

        if 'col' in etype:
            # 柱: XZ面内曲げ=dof4,10(Iy), YZ面内曲げ=dof5,11(Iz)
            # X方向荷重に対する塑性ヒンジ→XZ面内(dof4,10)
            # 両平面のヒンジを考慮するためdof4,5 両方を低減
            if ai < 1.0:
                for d in [2,4]:  # w,θy (Iy: XZ面内)
                    Kl[d, :] *= ai; Kl[:, d] *= ai
                for d in [1,5]:  # v,θz (Iz: YZ面内)
                    Kl[d, :] *= ai; Kl[:, d] *= ai
            if aj < 1.0:
                for d in [8,10]:
                    Kl[d, :] *= aj; Kl[:, d] *= aj
                for d in [7,11]:
                    Kl[d, :] *= aj; Kl[:, d] *= aj
        else:
            # 梁: 強軸=dof5,11
            if ai < 1.0:
                for d in [1,5]:
                    Kl[d, :] *= ai; Kl[:, d] *= ai
            if aj < 1.0:
                for d in [7,11]:
                    Kl[d, :] *= aj; Kl[:, d] *= aj

        Kg   = T.T @ Kl @ T
        dofs = [ni*6+k for k in range(6)] + [nj*6+k for k in range(6)]
        for a, da in enumerate(dofs):
            for b, db in enumerate(dofs):
                K_g[da, db] += Kg[a, b]
    return K_g

# ============================================================
# 6. 境界条件
# ============================================================
fixed_dofs = []
for iy in range(ny):
    for ix in range(nx):
        nb = node_id[(ix, iy, 0)]
        for k in range(6): fixed_dofs.append(nb*6+k)
free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

# ============================================================
# 7. 荷重ベクトル（逆三角形，グローバルX方向）
# ============================================================
story_h = [Lz[iz] for iz in range(1,nz)]
total_h = sum(story_h)
npf     = nx * ny

P_ref = np.zeros(ndof)
for k in range(nz-1):
    iz = k + 1
    pn = (story_h[k]/total_h) / npf
    for iy in range(ny):
        for ix in range(nx):
            P_ref[node_id[(ix,iy,iz)]*6 + 0] += pn  # グローバルX

print(f"荷重合計={P_ref.sum():.6f}")

# ============================================================
# 8. 端部モーメント計算
# ============================================================
def get_moments(u, nodes, elements):
    """
    各要素の端部曲げモーメントを返す。
    柱: XZ面内曲げ(Iy)→dof4,10 および YZ面内曲げ(Iz)→dof5,11
        → 塑性判定にはmax(|dof4|,|dof5|)を使用
        → 図示にはXZ面=dof4,10, YZ面=dof5,11
    梁: dof5,11
    戻り値: (Mi, Mj, Mp_e, Mi_z, Mj_z)
        Mi,Mj: XZ面内(柱はIy,梁はIz)
        Mi_z,Mj_z: YZ面内(柱はIz,梁=None)
    """
    results = []
    for eid, (ni, nj, etype) in enumerate(elements):
        T, L, ex, ey, ez = get_local_system(nodes[ni], nodes[nj], etype)
        if 'col' in etype:
            A_e,Iz_e,Iy_e,J_e = A_col,Iz_col,Iy_col,J_col
            Mp_e = Mp_col
        else:
            A_e,Iz_e,Iy_e,J_e = A_bm,Iz_bm,Iy_bm,J_bm
            Mp_e = Mp_bm

        dofs = [ni*6+k for k in range(6)] + [nj*6+k for k in range(6)]
        ue   = np.array([u[d] for d in dofs])
        ul   = T @ ue
        Kl   = local_stiffness(E, G, A_e, Iz_e, Iy_e, J_e, L)
        fl   = Kl @ ul

        if 'col' in etype:
            # XZ面内（Iy）: dof4=i端θy, dof10=j端θy
            Mi_xz  = fl[4];  Mj_xz  = fl[10]
            # YZ面内（Iz）: dof5=i端θz, dof11=j端θz
            Mi_yz  = fl[5];  Mj_yz  = fl[11]
            # 塑性判定：合成モーメント（または最大値）
            Mi = max(abs(Mi_xz), abs(Mi_yz)) * np.sign(Mi_xz if abs(Mi_xz)>=abs(Mi_yz) else Mi_yz)
            Mj = max(abs(Mj_xz), abs(Mj_yz)) * np.sign(Mj_xz if abs(Mj_xz)>=abs(Mj_yz) else Mj_yz)
            results.append((Mi_xz, Mj_xz, Mp_e, Mi_yz, Mj_yz))
        else:
            Mi = fl[5]; Mj = fl[11]
            results.append((Mi, Mj, Mp_e, None, None))
    return results

# ============================================================
# 9. 弾性解析で荷重スケールを確認
# ============================================================
hf_init = [(1.,1.)]*ne
K0  = assemble(nodes, elements, hf_init)
Kff = K0[np.ix_(free_dofs, free_dofs)]
uf0 = np.linalg.solve(Kff, P_ref[free_dofs])
u0  = np.zeros(ndof)
for k,d in enumerate(free_dofs): u0[d]=uf0[k]

M0 = get_moments(u0, nodes, elements)
# 柱のXZ面内最大モーメント
M_col_max  = max(max(abs(r[0]),abs(r[1])) for r in M0 if r[3] is not None)
# 梁の最大モーメント
M_beam_max = max(max(abs(r[0]),abs(r[1])) for r in M0 if r[3] is None)
print(f"λ=1 時 最大柱モーメント(XZ面内)={M_col_max:.2f} kN·m")
print(f"λ=1 時 最大梁モーメント        ={M_beam_max:.2f} kN·m")

lam_y_col  = Mp_col / M_col_max  if M_col_max  > 0 else 1e6
lam_y_beam = Mp_bm  / M_beam_max if M_beam_max > 0 else 1e6
lam_y = min(lam_y_col, lam_y_beam)
print(f"初降伏推定 λ ≈ {lam_y:.2f}")

# 単柱の理論確認
L_col = 4.0
k_th = 12*E*Iy_col/L_col**3 * nx*ny*(nz-1)/1  # 全柱の並列合計（概算）
top_n = node_id[(0,0,nz-1)]
top_dof = top_n*6+0
print(f"頂部X変位(λ=1): {u0[top_dof]*100:.4f} cm")

# ============================================================
# 10. Pushover増分解析
# ============================================================
n_steps      = 500
delta_lambda = lam_y * 0.05
tol          = 1e-8
max_iter     = 100

u             = np.zeros(ndof)
lam           = 0.0
hinge_factors = [(1.,1.)] * ne
hinge_i       = [False] * ne
hinge_j       = [False] * ne

history_lam         = [0.]
history_disp        = [0.]
history_hinge_count = [0]

print(f"\nPushover解析: δλ={delta_lambda:.3f}")

for step in range(n_steps):
    lam += delta_lambda
    for it in range(max_iter):
        K   = assemble(nodes, elements, hinge_factors)
        Kff = K[np.ix_(free_dofs, free_dofs)]
        Pf  = lam * P_ref[free_dofs]
        try:
            uf = np.linalg.solve(Kff, Pf)
        except np.linalg.LinAlgError:
            print(f"Step {step+1}: 特異→終了")
            lam -= delta_lambda; break

        u_new = np.zeros(ndof)
        for k,d in enumerate(free_dofs): u_new[d]=uf[k]

        M_all = get_moments(u_new, nodes, elements)
        nh_i  = list(hinge_i); nh_j = list(hinge_j); new_h = False

        for eid, res in enumerate(M_all):
            Mi_xz, Mj_xz, Mp_e = res[0], res[1], res[2]
            Mi_yz = res[3] if res[3] is not None else 0.
            Mj_yz = res[4] if res[4] is not None else 0.
            Mi_max = max(abs(Mi_xz), abs(Mi_yz))
            Mj_max = max(abs(Mj_xz), abs(Mj_yz))
            if not hinge_i[eid] and Mi_max >= Mp_e:
                nh_i[eid] = True; new_h = True
            if not hinge_j[eid] and Mj_max >= Mp_e:
                nh_j[eid] = True; new_h = True

        for eid in range(ne):
            hinge_factors[eid] = (0.001 if nh_i[eid] else 1., 0.001 if nh_j[eid] else 1.)

        du = np.linalg.norm(u_new[free_dofs]-u[free_dofs])
        u  = u_new; hinge_i = nh_i; hinge_j = nh_j
        if not new_h and du < tol: break

    total_h_count = sum(hinge_i)+sum(hinge_j)
    history_lam.append(lam); history_disp.append(u[top_dof])
    history_hinge_count.append(total_h_count)

    prev_h = history_hinge_count[-2] if len(history_hinge_count)>1 else 0
    if step%50==0 or total_h_count!=prev_h:
        print(f"Step {step+1:4d}: λ={lam:.3f}, disp={u[top_dof]*100:.3f}cm, ヒンジ={total_h_count}")

    if step>5 and len(history_disp)>4:
        d_last = abs(history_disp[-1]-history_disp[-2])
        d_prev = abs(history_disp[-3]-history_disp[-4])
        if d_prev>0 and d_last/d_prev>50:
            print(f"崩壊機構形成（Step {step+1}）"); break

print(f"\n解析完了: λ={lam:.3f}, ヒンジ={total_h_count}")

# ============================================================
# 11. 荷重-変位曲線
# ============================================================
fig, axes = plt.subplots(1,2,figsize=(14,6))
fig.suptitle('3D骨組 Pushover解析結果（バイリニア完全弾塑性）',fontsize=14)
disp_cm=[d*100 for d in history_disp]
ax1=axes[0]
ax1.plot(disp_cm, history_lam, 'b-', lw=2)
ax1.axvline(x=lam_y/abs(1/u0[top_dof])*100 if u0[top_dof]!=0 else 0,
            color='g', ls=':', alpha=0.6, label=f'初降伏推定 λ={lam_y:.1f}')
ax1.set_xlabel('最上層水平変位 [cm]',fontsize=12); ax1.set_ylabel('荷重係数 λ',fontsize=12)
ax1.set_title('荷重-変位曲線（Pushover Curve）',fontsize=12)
ax1.grid(True,alpha=0.3); ax1.set_xlim(left=0); ax1.set_ylim(bottom=0); ax1.legend()
ax2=axes[1]
ax2.plot(disp_cm, history_hinge_count,'r-s',ms=3,lw=1.5)
ax2.set_xlabel('最上層水平変位 [cm]',fontsize=12); ax2.set_ylabel('塑性ヒンジ数',fontsize=12)
ax2.set_title('塑性ヒンジ発生数の推移',fontsize=12)
ax2.grid(True,alpha=0.3); ax2.set_xlim(left=0); ax2.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'pushover_result.png'),dpi=150,bbox_inches='tight')
plt.show()

# ============================================================
# 12. 塑性ヒンジ一覧
# ============================================================
print("\n=== 塑性ヒンジ発生箇所 ===")
for eid,(ni,nj,etype) in enumerate(elements):
    if hinge_i[eid] or hinge_j[eid]:
        ci=nodes[ni]; cj=nodes[nj]
        print(f"要素{eid:3d}({etype:8s}): i{'●' if hinge_i[eid] else '○'}({ci[0]:.0f},{ci[1]:.0f},{ci[2]:.0f}) "
              f"j{'●' if hinge_j[eid] else '○'}({cj[0]:.0f},{cj[1]:.0f},{cj[2]:.0f})")

# ============================================================
# 13. 曲げモーメント分布図
# ============================================================
final_M = get_moments(u, nodes, elements)

def plot_moment(ax, nodes, elements, final_M, hinge_i, hinge_j,
                plane='xz', slice_idx=0, scale=None):
    """
    引張側にモーメント図を描画。
    plane='xz': Y=Ly[slice_idx]断面
      柱→Mi_xz(dof4), 梁→Mi(dof5)
    plane='yz': X=Lx[slice_idx]断面
      柱→Mi_yz(dof5), 梁→Mi(dof5)
    
    引張側:
      梁（水平）: 正モーメント→下端引張→材軸右手側=下側
      柱（鉛直）,XZ面: XZ面では柱ex=[0,1],n_right=[1,0]=+X→正モーメントで+X側が引張 ✓
      柱（鉛直）,YZ面: YZ面では柱ex=[0,1],n_right=[1,0]=+Y→正モーメントで+Y側が引張 ✓
    """
    if plane=='xz': hi,vi=0,2; ax.set_xlabel('X [m]',fontsize=10)
    else:           hi,vi=1,2; ax.set_xlabel('Y [m]',fontsize=10)
    ax.set_ylabel('Z [m]',fontsize=10)

    # 対象要素とモーメント値を収集
    eids_M = []
    for eid,(ni,nj,etype) in enumerate(elements):
        ci=np.array(nodes[ni]); cj=np.array(nodes[nj])
        if plane=='xz':
            if etype=='beam_y': continue
            if abs(ci[1]-Ly[slice_idx])>0.01 or abs(cj[1]-Ly[slice_idx])>0.01: continue
            # 柱→XZ面(dof4), 梁→dof5
            if 'col' in etype: Mi,Mj=final_M[eid][0],final_M[eid][1]
            else:               Mi,Mj=final_M[eid][0],final_M[eid][1]
        else:
            if etype=='beam_x': continue
            if abs(ci[0]-Lx[slice_idx])>0.01 or abs(cj[0]-Lx[slice_idx])>0.01: continue
            if 'col' in etype: Mi,Mj=final_M[eid][3],final_M[eid][4]
            else:               Mi,Mj=final_M[eid][0],final_M[eid][1]
        eids_M.append((eid,Mi,Mj,etype,ni,nj))

    if scale is None:
        vals=[max(abs(mi),abs(mj)) for _,mi,mj,_,_,_ in eids_M]
        M_max=max(vals) if vals and max(vals)>0 else 1.
        ref=max(max(Lx)-min(Lx), max(Ly)-min(Ly))
        scale=0.15*ref/M_max

    for (eid,Mi,Mj,etype,ni,nj) in eids_M:
        ci=np.array(nodes[ni]); cj=np.array(nodes[nj])
        ci2=np.array([ci[hi],ci[vi]]); cj2=np.array([cj[hi],cj[vi]])
        ax.plot([ci2[0],cj2[0]],[ci2[1],cj2[1]],'k-',lw=2.,zorder=3)
        L2=np.linalg.norm(cj2-ci2)
        if L2<1e-10: continue
        ex2=(cj2-ci2)/L2
        # 右手側法線（引張側）
        n_r=np.array([ex2[1],-ex2[0]])
        pi2=ci2+n_r*Mi*scale; pj2=cj2+n_r*Mj*scale
        px=[ci2[0],pi2[0],pj2[0],cj2[0]]; py=[ci2[1],pi2[1],pj2[1],cj2[1]]
        ax.fill(px,py,alpha=0.30,color='steelblue',zorder=1)
        ax.plot([ci2[0],pi2[0]],[ci2[1],pi2[1]],'b-',lw=0.8,zorder=2)
        ax.plot([pi2[0],pj2[0]],[pi2[1],pj2[1]],'b-',lw=1.5,zorder=2)
        ax.plot([pj2[0],cj2[0]],[cj2[1],pj2[1]],'b-',lw=0.8,zorder=2)
        off=n_r*0.12
        ax.text(pi2[0]+off[0],pi2[1]+off[1],f'{Mi:.0f}',fontsize=6,color='navy',ha='center',va='center',zorder=5)
        ax.text(pj2[0]+off[0],pj2[1]+off[1],f'{Mj:.0f}',fontsize=6,color='navy',ha='center',va='center',zorder=5)
        if hinge_i[eid]: ax.plot(ci2[0],ci2[1],'ro',ms=9,zorder=6,mfc='red',mec='darkred')
        if hinge_j[eid]: ax.plot(cj2[0],cj2[1],'ro',ms=9,zorder=6,mfc='red',mec='darkred')
    ax.set_aspect('equal'); ax.grid(True,alpha=0.2)
    return scale

# XZ面
fig_xz,axes_xz=plt.subplots(1,len(Ly),figsize=(9*len(Ly),11))
if len(Ly)==1: axes_xz=[axes_xz]
fig_xz.suptitle(f'曲げモーメント分布（XZ面）  解析終了時 λ={lam:.3f}',fontsize=13)
sc=None
for i in range(len(Ly)):
    sc=plot_moment(axes_xz[i],nodes,elements,final_M,hinge_i,hinge_j,plane='xz',slice_idx=i,scale=sc)
    axes_xz[i].set_title(f'Y={Ly[i]:.1f}m  (●=塑性ヒンジ)',fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'moment_xz.png'),dpi=150,bbox_inches='tight')
plt.show(); print("moment_xz.png 保存")

# YZ面
fig_yz,axes_yz=plt.subplots(1,len(Lx),figsize=(7*len(Lx),11))
if len(Lx)==1: axes_yz=[axes_yz]
fig_yz.suptitle(f'曲げモーメント分布（YZ面）  解析終了時 λ={lam:.3f}',fontsize=13)
sc2=None
for i in range(len(Lx)):
    sc2=plot_moment(axes_yz[i],nodes,elements,final_M,hinge_i,hinge_j,plane='yz',slice_idx=i,scale=sc2)
    axes_yz[i].set_title(f'X={Lx[i]:.1f}m  (●=塑性ヒンジ)',fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR,'moment_yz.png'),dpi=150,bbox_inches='tight')
plt.show(); print("moment_yz.png 保存")