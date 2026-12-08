"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not _is_int(iters) or iters <= 0 or not _is_int(seed):
        raise ValueError("iters phải là int dương và seed phải là int.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, families phải khác rỗng và có cùng tập ID.")

    by_family: dict[str, list[str]] = defaultdict(list)
    deltas: dict[str, float] = {}
    for task_id in a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ID phải là str khác rỗng.")
        val_a, val_b, fam = a[task_id], b[task_id], families[task_id]
        if not _is_finite(val_a) or not _is_finite(val_b):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ phải là str khác rỗng.")
        deltas[task_id] = float(val_a) - float(val_b)
        by_family[fam].append(task_id)

    groups = [
        [deltas[tid] for tid in sorted(by_family[fam])]
        for fam in sorted(by_family)
    ]
    total_n = len(deltas)
    point = sum(deltas.values()) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in groups:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo = boot_means[math.ceil(0.025 * iters) - 1]
    hi = boot_means[math.ceil(0.975 * iters) - 1]
    return float(point), float(lo), float(hi)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (list, tuple)) or any(not _is_int(k) or k <= 0 for k in k_list):
        raise ValueError("k_list phải là dãy int dương.")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list không được chứa giá trị trùng.")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (ckpt, tid)
        if key in pair_families and pair_families[key] != fam:
            raise ValueError(f"Cặp {key} có nhiều hơn một family.")
        pair_families[key] = fam
        if sample_idx in pair_samples[key]:
            raise ValueError(f"Trùng sample_idx trong cặp {key}.")
        pair_samples[key].add(sample_idx)
        pair_rows[key].append(row)
        by_ckpt[ckpt].append(row)

    for key, grp in pair_rows.items():
        greedy_count = sum(1 for r in grp if r["greedy"])
        non_greedy_count = len(grp) - greedy_count
        if greedy_count != 1 or non_greedy_count < 1:
            raise ValueError(f"Cặp {key} cần đúng một mẫu greedy và ít nhất một mẫu thường.")
        if any(k > non_greedy_count for k in k_list):
            raise ValueError(f"k vượt quá số mẫu thường của cặp {key}.")

    def _aggregate(subset_rows: list[dict], ckpt_name: str) -> dict:
        ids_in_subset = sorted({r["id"] for r in subset_rows})
        metrics: dict[str, float] = {}
        for k in k_list:
            vals = []
            for tid in ids_in_subset:
                non_greedy = [r for r in pair_rows[(ckpt_name, tid)] if not r["greedy"]]
                vals.append(pass_at_k(len(non_greedy), sum(r["correct"] for r in non_greedy), k))
            metrics[f"pass_at_{k}"] = sum(vals) / len(vals)
        greedy_rows = [r for r in subset_rows if r["greedy"]]
        metrics["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        metrics["format_rate"] = sum(1 for r in subset_rows if r["formatted"]) / len(subset_rows)
        metrics["truncation_rate"] = sum(1 for r in subset_rows if r["truncated"]) / len(subset_rows)
        metrics["mean_length"] = sum(r["length"] for r in subset_rows) / len(subset_rows)
        return metrics

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        block = _aggregate(ckpt_rows, ckpt)
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for r in ckpt_rows:
            by_fam[r["family"]].append(r)
        block["by_family"] = {fam: _aggregate(by_fam[fam], ckpt) for fam in sorted(by_fam)}
        summary[ckpt] = block
    return summary
