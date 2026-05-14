# Лабораторна робота №8
# Тема: Ресурси Keras. TensorFlow. Навчання лінійної регресії.
# Швиндін Єгор, група ІН-404

# Реалізація лінійної регресії засобами TensorFlow.
# Завдання: за допомогою TensorFlow побудувати модель y = k*x + b,
# яка навчиться апроксимувати дані, згенеровані за формулою
# y = 2x + 1 + ε (де ε - шум з нормальним розподілом).
# Очікуваний результат: k ≈ 2, b ≈ 1.

# У методичці використовується застарілий API TensorFlow 1.x
# (tf.placeholder, tf.Session, tf.variable_scope, tf.train.GradientDescentOptimizer),
# який повністю видалений у TensorFlow 2.x. Тому код переписано на
# сучасний TF 2.x з використанням tf.GradientTape для автоматичного
# обчислення градієнтів. Логіка алгоритму при цьому повністю
# відповідає опису у методичці.

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Для відтворюваності результатів
np.random.seed(42)
tf.random.set_seed(42)

# === 1) Генерація вхідних даних ===
# 1000 випадкових точок, цільові значення за формулою y = 2x + 1 + шум
n_samples = 1000
batch_size = 100
num_steps = 20000

# Згідно скріншоту коду в методичці, X на інтервалі [1, 10]
# (у тексті є невідповідність з [0;1], але на скріншоті коду саме [1,10]).
# При [0;1] шум std=2 робить дані практично нерозділимими.
X_data = np.random.uniform(1, 10, (n_samples, 1)).astype(np.float32)
y_data = (2 * X_data + 1
          + np.random.normal(0, 2, (n_samples, 1))).astype(np.float32)

# === 2-3) Ініціалізація параметрів моделі k та b ===
# k - початкове значення з нормального розподілу
# b - початкове значення 0
k = tf.Variable(tf.random.normal((1, 1)), name='slope')
b = tf.Variable(tf.zeros((1,)), name='bias')

# === 5) Оптимізатор - стохастичний градієнтний спуск (SGD) ===
# learning_rate підібраний так, щоб модель збігалася за 20000 ітерацій
optimizer = tf.keras.optimizers.SGD(learning_rate=0.00005)

# === 6) Цикл навчання ===
display_step = 100  # частота виведення прогресу
loss_history = []   # для відстеження зменшення помилки
k_history = []
b_history = []
all_loss = []       # повна історія для побудови графіка

print("Початок навчання...\n")

for i in range(num_steps):
    # Беремо випадковий міні-батч розміру batch_size
    indices = np.random.choice(n_samples, batch_size)
    X_batch = X_data[indices]
    y_batch = y_data[indices]

    # GradientTape - сучасний еквівалент tf.Session з автоматичним
    # обчисленням градієнтів
    with tf.GradientTape() as tape:
        # === 4) Модель і функція помилки ===
        # y_pred = X * k + b
        y_pred = tf.matmul(X_batch, k) + b
        # Сума квадратів відхилень (як у методичці - саме reduce_sum,
        # не mean, бо так TensorFlow оптимізує процес ефективніше)
        loss = tf.reduce_sum((y_batch - y_pred) ** 2)

    # Обчислення градієнтів та оновлення ваг k і b
    gradients = tape.gradient(loss, [k, b])
    optimizer.apply_gradients(zip(gradients, [k, b]))
    all_loss.append(loss.numpy())

    # Збереження для побудови графіка історії
    if (i + 1) % display_step == 0:
        loss_val = loss.numpy()
        k_val = k.numpy()[0, 0]
        b_val = b.numpy()[0]
        loss_history.append(loss_val)
        k_history.append(k_val)
        b_history.append(b_val)
        if (i + 1) % 2000 == 0 or i == 0:
            print(f"Епоха {i + 1}: loss={loss_val:.4f}, "
                  f"k={k_val:.4f}, b={b_val:.4f}")

# === Підсумкові значення ===
final_k = k.numpy()[0, 0]
final_b = b.numpy()[0]
print(f"\nНавчання завершене.")
print(f"Фінальні значення: k = {final_k:.4f}, b = {final_b:.4f}")
print(f"Очікувалось:       k = 2.0,    b = 1.0")

# === Візуалізація результатів ===

# 1. Вхідні точки і навчена лінія регресії
plt.figure(figsize=(8, 6))
plt.scatter(X_data, y_data, alpha=0.3, s=10, color='blue',
            label='Вхідні дані')
x_line = np.linspace(X_data.min(), X_data.max(), 100).reshape(-1, 1)
y_line_true = 2 * x_line + 1
y_line_pred = final_k * x_line + final_b
plt.plot(x_line, y_line_true, color='green', linewidth=2,
         label='Істинна функція y = 2x + 1')
plt.plot(x_line, y_line_pred, color='red', linewidth=2, linestyle='--',
         label=f'Навчена модель y = {final_k:.3f}x + {final_b:.3f}')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Лінійна регресія: результат навчання')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('task1_regression.png', dpi=100, bbox_inches='tight')

# 2. Графік зменшення помилки (з ковзним середнім для згладжування)
plt.figure(figsize=(8, 6))
all_loss_arr = np.array(all_loss)
# Ковзне середнє вікном 200
window = 200
moving_avg = np.convolve(all_loss_arr,
                          np.ones(window) / window, mode='valid')
plt.plot(np.arange(window - 1, num_steps), moving_avg,
         color='red', linewidth=1.5)
plt.xlabel('Ітерація')
plt.ylabel('Loss (сума квадратів відхилень, ковзне середнє)')
plt.title('Зменшення функції помилки під час навчання')
plt.grid(True, alpha=0.3)
plt.savefig('task1_loss.png', dpi=100, bbox_inches='tight')

# 3. Зміна параметрів k та b по ходу навчання
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(steps_axis, k_history, color='blue')
ax[0].axhline(y=2.0, color='green', linestyle='--', label='Істинне k = 2')
ax[0].set_xlabel('Ітерація')
ax[0].set_ylabel('Значення k')
ax[0].set_title('Збіжність параметра k')
ax[0].legend()
ax[0].grid(True, alpha=0.3)

ax[1].plot(steps_axis, b_history, color='orange')
ax[1].axhline(y=1.0, color='green', linestyle='--', label='Істинне b = 1')
ax[1].set_xlabel('Ітерація')
ax[1].set_ylabel('Значення b')
ax[1].set_title('Збіжність параметра b')
ax[1].legend()
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('task1_params.png', dpi=100, bbox_inches='tight')

plt.show()
