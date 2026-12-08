"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương (không nhận bool).")
    if type(seed) is not int:
        raise ValueError("seed phải là int (không nhận bool).")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[float]] = defaultdict(list)
    total_delta = 0.0
    for task_id in sorted(a):
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        val_a, val_b, fam = a[task_id], b[task_id], families[task_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong families phải là str khác rỗng.")
        delta = float(val_a) - float(val_b)
        by_family[fam].append(delta)
        total_delta += delta

    total_n = len(a)
    point_estimate = total_delta / total_n
    family_groups = [by_family[fam] for fam in sorted(by_family)]

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        sample_sum = 0.0
        for deltas in family_groups:
            m = len(deltas)
            for _ in range(m):
                sample_sum += deltas[rng.randrange(m)]
        boot_means.append(sample_sum / total_n)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_block(block_rows: list[dict], k_list: list[int]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    greedy_rows: list[dict] = []
    for row in block_rows:
        if row["greedy"]:
            greedy_rows.append(row)
        else:
            by_id[row["id"]].append(row)

    out: dict[str, float] = {}
    num_ids = len(by_id)
    for k in k_list:
        out[f"pass_at_{k}"] = sum(
            pass_at_k(len(samples), sum(item["correct"] for item in samples), k)
            for samples in by_id.values()
        ) / num_ids
    total_rows = len(block_rows)
    out["greedy_accuracy"] = sum(item["correct"] for item in greedy_rows) / len(greedy_rows)
    out["format_rate"] = sum(1 for item in block_rows if item["formatted"]) / total_rows
    out["truncation_rate"] = sum(1 for item in block_rows if item["truncated"]) / total_rows
    out["mean_length"] = sum(item["length"] for item in block_rows) / total_rows
    return out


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
        raise ValueError("rows phải là list các dict.")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list phải là tuple hoặc list các int dương duy nhất.")
    ks = list(k_list)
    if any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải chứa các int dương duy nhất (không nhận bool).")

    if not rows:
        return {}

    pair_family: dict[tuple[str, str], str] = {}
    pair_indices: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_greedy: dict[tuple[str, str], int] = defaultdict(int)
    pair_sampled: dict[tuple[str, str], int] = defaultdict(int)
    by_checkpoint: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, task_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Cặp {pair} có nhiều hơn một họ.")
        pair_family[pair] = fam
        if sample_idx in pair_indices[pair]:
            raise ValueError(f"Trùng sample_idx {sample_idx} cho cặp {pair}.")
        pair_indices[pair].add(sample_idx)
        if greedy:
            pair_greedy[pair] += 1
        else:
            pair_sampled[pair] += 1
        by_checkpoint[ckpt].append(row)

    max_k = max(ks) if ks else 0
    for pair in pair_family:
        if pair_greedy[pair] != 1:
            raise ValueError(f"Cặp {pair} phải có đúng một mẫu greedy.")
        if pair_sampled[pair] < 1:
            raise ValueError(f"Cặp {pair} phải có ít nhất một mẫu thường.")
        if max_k > pair_sampled[pair]:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường của cặp {pair}.")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_checkpoint):
        ckpt_rows = by_checkpoint[ckpt]
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            by_fam[row["family"]].append(row)
        summary = _aggregate_block(ckpt_rows, ks)
        summary["by_family"] = {
            fam: _aggregate_block(by_fam[fam], ks)
            for fam in sorted(by_fam)
        }
        result[ckpt] = summary
    return result
