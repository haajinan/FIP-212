from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 4 种电影类型，第 0 类为「科幻」
GENRES = ["Sci-Fi", "Romance", "Comedy", "Action"]

users = {
    "Alice": np.array([5, 1, 2, 4]),
    "Bob":   np.array([4, 2, 1, 5]),
    "Carol": np.array([1, 5, 5, 1]),
    "Dave":  np.array([5, 1, 2, 4]),
    "Eve":   np.array([3, 3, 3, 3]),
}


def cosine_similarity(u, v):
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0 or norm_v == 0:      # 零向量没有方向，按 0（不相似）处理，避免除零
        return 0.0
    return float(np.dot(u, v) / (norm_u * norm_v))


def euclidean_distance(u, v):
    return float(np.linalg.norm(u - v))


def task1():
    print("== Task 1: Alice vs others (cosine / euclidean) ==")
    print(f"{'user':<8}{'cos':>8}{'dist':>8}")

    rows = []
    for name, vec in users.items():
        if name == "Alice":
            continue
        cos = cosine_similarity(users["Alice"], vec)
        dist = euclidean_distance(users["Alice"], vec)
        rows.append((name, cos, dist))
        print(f"{name:<8}{cos:>8.3f}{dist:>8.3f}")

    most_cos = max(rows, key=lambda r: r[1])
    most_dist = min(rows, key=lambda r: r[2])
    print(f"most similar by cosine   : {most_cos[0]} (cos={most_cos[1]:.3f})")
    print(f"nearest by euclidean     : {most_dist[0]} (dist={most_dist[2]:.3f})")
    print(f"two metrics agree        : {most_cos[0] == most_dist[0]}")
    print(f"full ranking by cosine   : {[r[0] for r in sorted(rows, key=lambda r: -r[1])]}")
    print(f"full ranking by euclidean: {[r[0] for r in sorted(rows, key=lambda r: r[2])]}")
    print()


def best_match(name):
    target = users[name]
    best_name, best_cos = None, -1.0
    for other, vec in users.items():
        if other == name:
            continue
        cos = cosine_similarity(target, vec)
        if cos > best_cos:
            best_name, best_cos = other, cos
    return best_name, best_cos


def task2():
    print("== Task 2: nearest-neighbour recommendation for Carol ==")
    for other in users:
        if other != "Carol":
            print(f"  cos(Carol, {other:<5}) = {cosine_similarity(users['Carol'], users[other]):.3f}")

    name, cos = best_match("Carol")
    print(f"most similar user to Carol: {name}, cos={cos:.3f}")

    fav = int(np.argmax(users[name]))          # 该用户评分最高的类别
    print(f"{name} favourite genre: index {fav} ({GENRES[fav]}), score {users[name][fav]}")

    if fav == 0:                               # 第 0 类即「科幻」
        print(f"recommend: Carol has not seen {GENRES[0]}, "
              f"so take {name}'s {GENRES[0]} score = {users[name][0]}")
    else:
        print(f"{name} does not rate {GENRES[0]} highest -> no {GENRES[0]} recommendation this round")
    print()


def task3():
    print("== Task 3: document similarity (bag of words) ==")
    docs = {
        "doc1": np.array([3, 2, 1, 2, 1]),
        "doc2": np.array([2, 3, 2, 1, 2]),
        "doc3": np.array([0, 0, 0, 5, 0]),
    }
    names = list(docs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            print(f"  {a} vs {b}: cos={cosine_similarity(docs[a], docs[b]):.3f}")

    c12 = cosine_similarity(docs["doc1"], docs["doc2"])
    c13 = cosine_similarity(docs["doc1"], docs["doc3"])
    closer = "doc2" if c12 > c13 else "doc3"
    print(f"doc1 is closer to {closer} (cos12={c12:.3f}, cos13={c13:.3f})")

    doc4 = np.zeros(5)
    doc4[0] = 100
    print(f"cos(doc1, Python x100) = {cosine_similarity(docs['doc1'], doc4):.3f}"
          f"   (doc1 is not aligned with the Python axis alone)")
    print()


def bonus_similarity_matrix():
    print("== Bonus: similarity matrix by matrix multiplication ==")
    np.random.seed(42)
    ratings = np.random.randint(1, 6, size=(10, 5))          # (10, 5)

    norms = np.linalg.norm(ratings, axis=1, keepdims=True)   # (10, 1) 每个用户一行
    normalized = ratings / norms                             # 广播 -> 单位向量
    sim_matrix = normalized @ normalized.T                   # (10,5)@(5,10) -> (10,10)

    print(f"  sim_matrix shape {sim_matrix.shape}, diagonal all 1: "
          f"{np.allclose(np.diag(sim_matrix), 1.0)}")

    sim_0 = sim_matrix[0].copy()
    sim_0[0] = -1                                            # 排除自己
    best = int(np.argmax(sim_0))
    manual = cosine_similarity(ratings[0], ratings[best])
    print(f"  most similar to user 0: user {best}, sim={sim_0[best]:.3f}")
    print(f"  manual cosine_similarity(ratings[0], ratings[{best}]) = {manual:.3f}"
          f"  -> match: {np.isclose(manual, sim_0[best])}")
    print(f"  raw inner product ratings[0]·ratings[{best}] = {int(np.dot(ratings[0], ratings[best]))}"
          f"  (inner product, not similarity)")
    print()


def plot_alice_bob(path="alice_bob.png"):
    out = Path(__file__).with_name(path)
    alice, bob = users["Alice"], users["Bob"]
    cos = cosine_similarity(alice, bob)
    dist = euclidean_distance(alice, bob)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.plot(alice, marker="o", linewidth=2, label="Alice [5, 1, 2, 4]")
    ax.plot(bob, marker="s", linewidth=2, label="Bob [4, 2, 1, 5]")
    ax.set_xticks(range(len(GENRES)), GENRES)
    ax.set_xlabel("Movie genre")
    ax.set_ylabel("Rating")
    ax.set_ylim(0, 6)
    ax.set_title(f"Alice vs Bob  (cos={cos:.3f}, dist={dist:.3f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"figure saved: {out}")


if __name__ == "__main__":
    task1()
    task2()
    task3()
    bonus_similarity_matrix()
    plot_alice_bob()
