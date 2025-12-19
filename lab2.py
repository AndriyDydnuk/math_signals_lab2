import numpy as np
import matplotlib.pyplot as plt
import time
import os
import math

# Папка для результатів
output_dir = "lab2_results"
os.makedirs(output_dir, exist_ok=True)

# --------------------------
# Параметри
# --------------------------
n = 8
N = 10 + n  # Частина I: N = 18
np.random.seed(0)  # для відтворюваності прикладу
f = np.random.rand(N)  # вхідний вектор

# --------------------------
# Частина I: ДПФ (власна реалізація у тригонометричній формі)
# --------------------------
def fourier_coefficients_trig(f, N):
    C = []
    start = time.time()
    mult_count = 0
    add_count = 0

    for k in range(N):
        Ak = 0.0
        Bk = 0.0
        for n_idx in range(N):
            angle = 2 * np.pi * k * n_idx / N
            Ak += f[n_idx] * np.cos(angle)
            Bk -= f[n_idx] * np.sin(angle)
            mult_count += 2
            add_count += 2
        Ak *= 2.0 / N
        Bk *= 2.0 / N
        C.append(complex(Ak, Bk))
    elapsed = time.time() - start
    return np.array(C), elapsed, mult_count, add_count

C, elapsed, mult_count, add_count = fourier_coefficients_trig(f, N)

# Спектри
amplitude_spectrum = np.abs(C)
phase_spectrum = np.angle(C)

# Збереження графіків частина I
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.stem(amplitude_spectrum)
plt.title("Амплітудний спектр |Ck| (частина I)")
plt.xlabel("k")
plt.ylabel("Амплітуда")

plt.subplot(1,2,2)
plt.stem(phase_spectrum)
plt.title("Фазовий спектр arg(Ck) (частина I)")
plt.xlabel("k")
plt.ylabel("Фаза (рад)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "part1_spectrum.png"))
plt.close()

# --------------------------
# Частина II: формування 8 відліків за бітами числа N2 = 96 + n
# --------------------------
N2 = 96 + n  # 104 при n=8
binary_rep = bin(N2)[2:].zfill(8)  # '1101000' -> '01101000' depending, але далі вставимо старший розряд як в умові
# У умові: "Для n - непарного варіанту до отриманого N у 8-й розряд вставити 1, парним варіантам вставити 0."
# Ми вставляємо на початок (старший розряд) 0 для парного n:
binary_with_insert = '0' + binary_rep  # отримаємо 9-розрядний ряд, беремо перші 8 для відліків
bits8 = [int(b) for b in binary_with_insert[:8]]
samples = np.array(bits8, dtype=float)  # сигнали як float для DFT

# DFT коефіцієнти (використаємо numpy для швидкості; це звичайна DFT без нормалізації)
C2 = np.fft.fft(samples)  # формула: Ck = sum_n s_n * exp(-j 2pi k n / N)
# Для IDFT numpy.ifft робить 1/N factor автоматично

# Побудова відтвореного сигналу s(t) як неперервна інтерполяція (сума експонент)
t = np.linspace(0, 1, 500)
s_t = np.zeros_like(t, dtype=float)
for k in range(len(samples)):
    # відповідно до IDFT: s(t) = (1/N) * sum_k Ck * exp(j 2π k t / N)
    s_t += np.real((1.0/len(samples)) * C2[k] * np.exp(1j * 2 * np.pi * k * t / len(samples)))

plt.figure(figsize=(10,4))
plt.plot(t, s_t)
plt.title("Відтворений аналоговий сигнал s(t) (частина II)")
plt.xlabel("t (нормований)")
plt.ylabel("s(t)")
plt.grid(True)
plt.savefig(os.path.join(output_dir, "part2_signal.png"))
plt.close()

# --------------------------
# Частина III: Обернене ДПФ (перевірка)
# --------------------------
s_reconstructed = np.fft.ifft(C2)  # це повинно відновити samples (включаючи малу числову похибку)

# --------------------------
# Побудова АНАЛІТИЧНОГО ВИРАЗУ s(t) та підстановка t=0, t=1
# --------------------------
# Аналітичний вираз (символьний-подібний) у формі: s(t) = (1/N) * sum_{k=0}^{N-1} Ck * e^{j 2π k t / N}
N_samples = len(samples)
def complex_to_str(z, prec=6):
    a = round(z.real, prec)
    b = round(z.imag, prec)
    if b == 0:
        return f"{a}"
    if a == 0:
        return f"{b}j"
    sign = '+' if b >= 0 else '-'
    return f"({a}{sign}{abs(b)}j)"

terms = [f"C_{k}*exp(j*2*pi*{k}*t/{N_samples})" for k in range(N_samples)]
analytic_expr = f"s(t) = (1/{N_samples}) * [ " + " + ".join(terms) + " ]"

# Підстановка t=0 та t=1 (тут t — нормований час в інтервалі одного періоду)
def eval_analytic_at_t(tval):
    val = 0+0j
    for k in range(N_samples):
        val += (1.0/N_samples) * C2[k] * np.exp(1j * 2 * np.pi * k * tval / N_samples)
    return val

t0_val = eval_analytic_at_t(0.0)
t1_val = eval_analytic_at_t(1.0)  # t=1 — це повний період; повинно збігатися із s(0) при періодичності
inverse_dft_formula = r"""
Формула для зворотного дискретного перетворення Фур'є (ЗДПФ):

s(nTδ) = Σ_{k=0}^{N−1} C_k · e^{j·2π·k·n/N}

або, розклавши експоненту за формулою Ейлера:

s(nTδ) = Σ_{k=0}^{N−1} [ Re(C_k) + j·Im(C_k) ] [ cos(2πkn/N) + j·sin(2πkn/N) ]

Після розкриття дужок:

s(nTδ) = Σ_{k=0}^{N−1} [ Re(C_k)·cos(2πkn/N) − Im(C_k)·sin(2πkn/N) ]
        + j·Σ_{k=0}^{N−1} [ Re(C_k)·sin(2πkn/N) + Im(C_k)·cos(2πkn/N) ]

Для дійсного сигналу враховується лише дійсна частина:

s(nTδ) = Σ_{k=0}^{N−1} [ Re(C_k)·cos(2πkn/N) − Im(C_k)·sin(2πkn/N) ]
"""
# 2. Практична (обчислювальна) формула, яка відповідає реалізації у коді
N_samples = len(samples)
practical_formula = "s(t) = (1/{}) * [ ".format(N_samples)
terms = [f"C_{k}·e^(j·2π·{k}·t/{N_samples})" for k in range(N_samples)]
practical_formula += " + ".join(terms) + " ]"


# --------------------------
# Запис у звіт (report.txt)
# --------------------------
report_path = os.path.join(output_dir, "report.txt")

with open(report_path, "w", encoding="utf-8") as fout:
    fout.write("Лабораторна робота №2: Дискретне перетворення Фур'є\n")
    fout.write("="*70 + "\n\n")

    fout.write("Частина I — Обчислення ДПФ (тригонометрична форма)\n")
    fout.write(f"N = {N}\n")
    fout.write(f"Час обчислення: {elapsed:.6f} c\n")
    fout.write(f"Кількість операцій множення: {mult_count}\n")
    fout.write(f"Кількість операцій додавання: {add_count}\n\n")

    fout.write("Частина II — Відтворення сигналу\n")
    fout.write(f"N2 = {N2}\n")
    fout.write(f"Бінарне представлення N: {binary_with_insert}\n")
    fout.write(f"Вихідні 8 відліків s(nTδ): {samples.tolist()}\n\n")

    fout.write("DFT коефіцієнти Ck:\n")
    for k in range(len(samples)):
        fout.write(f"C[{k}] = {np.round(C2[k], 6)}\n")
    fout.write("\n")

    fout.write("Обернене ДПФ (numpy.ifft):\n")
    for i, val in enumerate(s_reconstructed):
        fout.write(f"s({i}) = {np.round(val, 6)}\n")
    fout.write("\nАналітична формула для зворотного ДПФ:\n")
    fout.write(inverse_dft_formula.strip())
    fout.write("\n\nФормула для обчислення відтвореного сигналу (без підставлення числових значень):\n")
    fout.write(practical_formula + "\n")

print(f"\n✅ Звіт сформовано у папці '{output_dir}'")
print(f"Файли: {os.listdir(output_dir)}")