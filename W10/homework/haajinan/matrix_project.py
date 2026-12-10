import numpy as np

# 一个矩形的 4 个顶点，每行一个点 (x, y)，形状 (4, 2)
points = np.array([
    [0, 0],   # 左下
    [2, 0],   # 右下
    [2, 1],   # 右上
    [0, 1],   # 左上
], dtype=float)

S_uniform = np.array([[2, 0], [0, 2]])   # 均匀缩放 (2, 2)，复合变换用
S_uneven = np.array([[2, 0], [0, 3]])    # 非均匀缩放 (x*2, y*3)，任务 1 用
R = np.array([[0, -1], [1, 0]])          # 逆时针旋转 90°


def apply(M, pts):
    return (M @ pts.T).T


def show(title, pts):
    print(title)
    for (x, y) in pts:
        print(f"  ({x:6.1f}, {y:6.1f})")


def task1_scaling():
    print("== Task 1: scaling S_uneven = [[2,0],[0,3]] ==")
    out = apply(S_uneven, points)
    show("original:", points)
    show("scaled  :", out)
    assert np.allclose(out, [[0, 0], [4, 0], [4, 3], [0, 3]])
    print("  -> x scaled by 2, y scaled by 3: the 2x1 rectangle becomes 4x3\n")


def task2_rotation():
    print("== Task 2: rotation R = [[0,-1],[1,0]] (90 deg CCW) ==")
    out = apply(R, points)
    show("rotated :", out)
    assert np.allclose(out, [[0, 0], [0, 2], [-1, 2], [-1, 0]])
    print("  -> every point moves by (x, y) -> (-y, x), i.e. into the 2nd quadrant\n")


def task3_composite():
    print("== Task 3: composite, rotate first then scale by (2,2) ==")
    M = S_uniform @ R                      # 矩阵从右向左作用：先 R，后 S
    print(f"  S @ R = {M.tolist()}")
    out = apply(M, points)
    show("result  :", out)
    assert np.allclose(out, [[0, 0], [0, 4], [-2, 4], [-2, 0]])
    print("  -> one line does rotate-then-scale for all 4 points at once\n")


def task4_manual_check():
    print("== Task 4: manual verification of two points ==")
    M = S_uniform @ R

    p0 = np.array([0, 0])
    p1 = np.array([2, 0])
    expect0 = np.array([0, 0])
    expect1 = np.array([0, 4])
    got0, got1 = M @ p0, M @ p1
    print(f"  [0,0] -> manual {expect0}, program {got0}")
    print(f"  [2,0] -> manual {expect1}, program {got1}")
    assert np.allclose(got0, expect0) and np.allclose(got1, expect1)
    print("  -> manual and program agree\n")


def task5_order_matters():
    print("== Task 5: S @ R vs R @ S (matrix product is not commutative) ==")
    SR = S_uneven @ R
    RS = R @ S_uneven
    print(f"  S_uneven @ R = {SR.tolist()}   (rotate then scale)")
    print(f"  R @ S_uneven = {RS.tolist()}   (scale then rotate)")
    print(f"  equal? {np.allclose(SR, RS)}")
    print(f"  S_uniform @ R == R @ S_uniform ? "
          f"{np.allclose(S_uniform @ R, R @ S_uniform)}  (uniform scale is special)\n")


def extension_rotate_about_point():
    """拓展：绕点 (1, 0.5) 旋转 90°，用 3x3 齐次坐标实现平移。

    平移不能用 2x2 矩阵表示，所以把点升到 (x, y, 1)：
        M = T(-c) ... 先平移到原点，旋转，再平移回去 -> M = T(c) @ R3 @ T(-c)
    """
    print("== Extension: rotate about the centre (1, 0.5) with homogeneous coords ==")
    cx, cy = 1.0, 0.5

    T_back = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)  # 移到原点
    T_fwd = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)     # 移回去
    R3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)         # 90° 旋转

    M = T_fwd @ R3 @ T_back
    print(f"  M = T(c) @ R3 @ T(-c) =\n{M}")

    pts_h = np.hstack([points, np.ones((points.shape[0], 1))])   # (4,3)
    out_h = (M @ pts_h.T).T
    out = out_h[:, :2]
    show("rotated about (1, 0.5):", out)
    
    assert np.allclose(out, [[1.5, -0.5], [1.5, 1.5], [0.5, 1.5], [0.5, -0.5]])
    assert np.allclose((M @ np.array([cx, cy, 1.0]))[:2], [cx, cy])
    print("  -> the centre (1, 0.5) stays fixed, so rotation is about that point\n")


def shape_trace():
    print("== Shape trace ==")
    print(f"  points        {points.shape}")
    print(f"  points.T      {points.T.shape}")
    print(f"  S @ R         {(S_uniform @ R).shape}")
    print(f"  result        {((S_uniform @ R) @ points.T).shape} -> .T -> "
          f"{(((S_uniform @ R) @ points.T).T).shape}\n")


if __name__ == "__main__":
    shape_trace()
    task1_scaling()
    task2_rotation()
    task3_composite()
    task4_manual_check()
    task5_order_matters()
    extension_rotate_about_point()
    print("all asserts passed")
