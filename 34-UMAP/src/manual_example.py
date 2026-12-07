from math import exp, log2

X = (0.0, 1.0, 3.0, 4.0)
K = 3  
TARGET = log2(K)


def sigma_for(distances: tuple[float, ...]) -> float:
    rho = min(distances)
    lo, hi = 1e-12, 100.0
    for _ in range(100):
        mid = (lo + hi) / 2
        total = sum(exp(-max(0.0, d - rho) / mid) for d in distances)
        if total < TARGET:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main() -> None:
    directed = {}
    for i, x in enumerate(X):
        distances = tuple(abs(x - y) for j, y in enumerate(X) if i != j)
        rho = min(distances)
        sigma = sigma_for(distances)
        print(f"x{i}={x:g}: distances={distances}, rho={rho:.0f}, sigma={sigma:.6f}")
        assert abs(sum(exp(-max(0, d-rho)/sigma) for d in distances)-TARGET) < 1e-12
        for j, y in enumerate(X):
            if i != j:
                directed[i, j] = exp(-max(0.0, abs(x-y)-rho)/sigma)
    for i in range(len(X)):
        for j in range(i+1, len(X)):
            p, r = directed[i, j], directed[j, i]
            print(f"{i}-{j}: p(j|i)={p:.6f}, p(i|j)={r:.6f}, w={p+r-p*r:.6f}")
    assert abs(directed[0, 2] - 0.3647098246179012) < 1e-10
    assert abs(directed[2, 0] - 0.17119967551910537) < 1e-10

    r = 2.0
    q = 1 / (1 + r**2)
    gradient_i1 = 2 * (0.0 - 2.0) / (1 + r**2)
    assert q == 0.2 and gradient_i1 == -0.8
    print(f"Иллюстрация шага: r={r:g}, q={q:.1f}, dL/dy_i1={gradient_i1:.1f}")


if __name__ == "__main__":
    main()
