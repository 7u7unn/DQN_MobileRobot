# 📄 **Deep Q-Network (DQN) for TurtleBot3 Navigation**

Implementasi Deep Reinforcement Learning pada TurtleBot3 dengan Algoritma Deep Q-Network (DQN) untuk navigasi otonom di lingkungan Gazebo dengan obstacle avoidance.

---

## 📋 **Daftar Isi**

1. Pendahuluan
2. Teori Deep Q-Network
3. Arsitektur Sistem
4. State Space
5. Action Space
6. Reward Function
7. Hyperparameters
8. Training Components
9. Training Process
10. Logging
11. Performance Metrics
12. Tuning Tips
13. Usage
14. References
15. Authors

---

# 1. 🎯 **Pendahuluan**

Deep Reinforcement Learning (DRL) berkembang sebagai pendekatan kuat untuk navigasi robot mobile. Pada TurtleBot3, kemampuan untuk mencapai target sambil menghindari rintangan sangat penting untuk implementasi dunia nyata. Algoritma **Deep Q-Network (DQN)** menggabungkan Q-Learning dan Deep Neural Network untuk mengestimasi Q-value dari state continuous berdimensi tinggi, sehingga tidak memerlukan tabel Q seperti Q-Learning tabular.

Pada penelitian ini, TurtleBot3 dilatih untuk bergerak secara otonom menuju tujuan (goal) menggunakan input LiDAR dan odometry secara langsung.

---

# 2. 🎓 **Teori Deep Q-Network**

DQN adalah perluasan dari Q-Learning klasik, di mana Q-function didekati menggunakan **deep neural network**:

$$Q(s,a) \approx Q_\theta(s,a)$$

Tujuan utama adalah meminimalkan Bellman loss:

$$L = \left[r + \gamma \cdot \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s,a)\right]^2$$

Dengan:
- $Q_\theta$ = current network (online)
- $Q_{\theta^-}$ = target network (fixed parameters)
- $\gamma$ = discount factor (0.99)
- $r$ = reward

### Karakteristik DQN:

- ✓ Mengatasi state continuous → tidak butuh discretization
- ✓ Memakai neural network → menangani input LiDAR yang besar
- ✓ Menggunakan replay buffer → meningkatkan stabilitas
- ✓ Menggunakan target network → mengurangi korelasi update

---

# 3. 🏗️ **Arsitektur Sistem**

## **3.1 Diagram Alur Sistem Utama**

```
┌─────────────────────────────────────────────────────────┐
│                      DQN Agent                          │
│                   (dqn_agent.py)                        │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │     Q-Network (Online)                           │  │
│  │  Input: state(26) → Dense(512) → Dense(256)      │  │
│  │         → Dense(128) → Output Q-values(5)        │  │
│  └──────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Target Network (Copy)                           │  │
│  │  Update setiap 2000 training steps               │  │
│  └──────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Experience Replay Buffer (Deque: 1,000,000)    │  │
│  │  Store: (state, action, reward, next_state,     │  │
│  │         done)                                    │  │
│  └──────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │  ε-Greedy Policy                                 │  │
│  │  Exploration vs Exploitation Balance             │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────┬───────────────────────────────────┘
                     │ ROS2 Service: Dqn.srv
                     │ Request: action
                     │ Response: (state, reward, done)
                     ▼
┌─────────────────────────────────────────────────────────┐
│               Environment Node                          │
│            (dqn_environment.py)                         │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │  State Calculation                               │  │
│  │  • goal_distance, goal_angle                     │  │
│  │  • 24 LiDAR front ranges                         │  │
│  └──────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Reward Shaping                                  │  │
│  │  • Terminal: ±200, -100                          │  │
│  │  • Per-step: Distance + Angle rewards            │  │
│  └──────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Action Execution & Episode Management           │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────┬───────────────────────────────────┘
                     │ /cmd_vel, /scan, /odom
                     ▼
       ┌─────────────────────────────┐
       │  Gazebo Simulator           │
       │  + TurtleBot3 Model         │
       │  + Environment (obstacles)  │
       └─────────────────────────────┘
```

## **3.2 Arsitektur Neural Network**

```
┌──────────────────────────────────────┐
│   INPUT LAYER (26 nodes)             │
│  [goal_dist, goal_angle, lidar[24]]  │
└──────────────┬───────────────────────┘
               │
               ▼
     ┌──────────────────────┐
     │ Dense Layer 1 (512)  │
     │ Activation: ReLU     │
     │ y = max(0, Wx + b)   │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ Dense Layer 2 (256)  │
     │ Activation: ReLU     │
     │ y = max(0, Wx + b)   │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ Dense Layer 3 (128)  │
     │ Activation: ReLU     │
     │ y = max(0, Wx + b)   │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ OUTPUT LAYER (5)     │
     │ Activation: Linear   │
     │ Q(s,0), Q(s,1), ...  │
     │ Q(s,2), Q(s,3),      │
     │ Q(s,4)               │
     └──────────────────────┘

Parameter count: ~200k weights
Optimizer: Adam (lr=0.0006)
Loss: Mean Squared Error (MSE)
```

## **3.3 Penjelasan Komponen**

- **dqn_agent.py**: Node utama yang mengandung DQN agent dengan Q-network, target network, replay buffer, ε-greedy policy, dan training loop
- **dqn_environment.py**: Node environment yang mengelola state, reward, action execution, dan episode termination
- **Gazebo + TurtleBot3**: Simulator fisika untuk testing dan training navigasi otonom

---

# 4. 📊 **State Space**

State continuous dari environment (26 dimensi):
```
state = [
    goal_distance,
    goal_angle,
    front_lidar_0,
    ...
    front_lidar_23
]
```

### Statistik State:

| Parameter              | Nilai     | Keterangan                |
|------------------------|-----------|--------------------------|
| Dimensi total          | 26        | Input neural network      |
| Goal distance range    | 0 - 5 m   | Continuous               |
| Goal angle range       | -π to π   | Radian                    |
| LiDAR max distance     | 3.5 m     | Clipped infinity          |
| LiDAR resolution       | 24 rays   | Depan robot (360°)        |

### Penjelasan:

- `goal_distance` → jarak euclidean robot ke goal
- `goal_angle` → bearing angle (arah goal relatif terhadap heading robot)
- `front_ranges` → 24 nilai LiDAR bagian depan robot (0° hingga 180°)

State **tidak di-discretize** dan langsung diproses oleh neural network.

---

# 5. 🎮 **Action Space**

DQN menggunakan 5 aksi diskrit yang sesuai dengan TurtleBot3:

| Action | Linear (m/s) | Angular (rad/s) | Deskripsi             |
|--------|--------------|-----------------|----------------------|
| 0      | 0.2          | +1.5            | Putar kiri cepat      |
| 1      | 0.2          | +0.75           | Maju + belok kiri     |
| 2      | 0.2          | 0.0             | Maju lurus            |
| 3      | 0.2          | -0.75           | Maju + belok kanan    |
| 4      | 0.2          | -1.5            | Putar kanan cepat     |

**Durasi eksekusi:** 0.8 detik per action (set di timer_callback)

---

# 6. 🎁 **Reward Function**

Reward dirancang untuk mendorong robot mencapai goal sambil menghindari obstacle.

## **6.1 Terminal Rewards (Akhir Episode)**

| Kondisi                            | Reward | Keterangan              |
|------------------------------------|--------|-------------------------|
| Goal reached (dist < 0.25m)        | +200   | Sukses navigasi         |
| Collision (min_obstacle < 0.15m)   | -100   | Tabrakan dengan obstacle |
| Timeout (steps ≥ 6000)             | -100   | Batas waktu terlampaui  |

## **6.2 Step Rewards (Per-Step)**

### **Distance Reward** ($R_d$)

Robot mendapat reward positif saat bergerak mendekat ke goal:

$$R_d = 100 \cdot (d_{old} - d_{new})$$

Contoh:
- Jika robot maju 1 cm (0.01m) → $R_d = 100 \times 0.01 = 1.0$ point
- Jika robot mundur → $R_d < 0$ (negatif)

### **Angle Reward** ($R_\theta$)

Robot diberi reward saat menghadap goal:

$$R_\theta = 0.5 \cdot \left(1 - \frac{2|\theta_e|}{\pi}\right)$$

Contoh:
- Jika sejajar dengan goal ($\theta_e \approx 0$) → $R_\theta \approx 0.5$
- Jika menghadap belakang ($\theta_e \approx \pi$) → $R_\theta \approx -0.5$

### **Total Reward Per Step**

$$R_{total} = R_d + R_\theta$$

**Episode Total Score** = $\sum_{t=1}^{T} R_t$ (sum semua reward dalam episode)

---

# 8. 🔧 **Training Components**

## **8.1 Loss Function**

Loss DQN menggunakan Mean Squared Error (MSE) pada Bellman residual:

$$L = (y - Q_\theta(s,a))^2$$

Dengan target value:

$$y = r + \gamma \cdot \max_{a'} Q_{\theta^-}(s', a')$$

**Penjelasan:**
- $r$ = reward yang diterima dari environment
- $\gamma = 0.99$ = discount factor (weight untuk future reward)
- $Q_{\theta^-}(s', a')$ = Q-value dari **target network** pada next state
- $Q_\theta(s,a)$ = predicted Q-value dari **online network**

**Contoh perhitungan:**
```
Transition: (s, a=2, r=1.5, s', done=False)

Target network prediksi: Q_θ⁻(s', ·) = [2.1, 1.8, 2.5, 1.9, 2.0]
max Q_θ⁻(s', a') = 2.5

y = 1.5 + 0.99 × 2.5 = 1.5 + 2.475 = 3.975

Online network prediksi: Q_θ(s, ·) = [1.8, 2.2, 2.1, 1.9, 2.0]
Q_θ(s, a=2) = 2.1

L = (3.975 - 2.1)² = 1.875² ≈ 3.516
```

## **8.2 Target Network**

Salinan eksak dari Q-network dengan mekanisme update periodik:

* Update setiap **2000 training steps**
* Stabilkan proses learning (mencegah moving target problem)
* Dekorrelasi update Q-values

---

## **8.3 Experience Replay Buffer**

Menyimpan pengalaman dalam format:

```python
transition = (state, action, reward, next_state, done)
```

**Karakteristik:**
- **Kapasitas:** 1,000,000 tuple (FIFO deque)
- **Pengambilan:** Random sampling batch_size=64
- **Fungsi:** Dekorrelasi data sequential, mengurangi variance

---

# 7. ⚙️ **Hyperparameters**

| Parameter                | Nilai     | Deskripsi                        |
|--------------------------|-----------|----------------------------------|
| **Network**              |           |                                  |
| State size               | 26        | Input dimensi                    |
| Action size              | 5         | Output dimensi                   |
| Layer 1 (Dense)          | 512       | ReLU activation                  |
| Layer 2 (Dense)          | 256       | ReLU activation                  |
| Layer 3 (Dense)          | 128       | ReLU activation                  |
| Output (Dense)           | 5         | Linear activation (Q-values)     |
| **Learning**             |           |                                  |
| Discount factor ($\gamma$) | 0.99   | Weight untuk future reward       |
| Learning rate ($\alpha$) | 0.0006    | Adam optimizer                   |
| Optimizer                | Adam      | Adaptive learning rate           |
| Loss function            | MSE       | Mean Squared Error               |
| **Exploration**          |           |                                  |
| Initial $\epsilon$       | 1.0       | Full exploration awal            |
| $\epsilon$ decay         | 0.999     | Per episode                      |
| $\epsilon$ min           | 0.05      | Minimum exploration (5%)         |
| **Experience Replay**    |           |                                  |
| Buffer capacity          | 1,000,000 | Max tuple yang disimpan          |
| Min replay size          | 64        | Sebelum mulai training           |
| Batch size               | 64        | Mini-batch untuk training        |
| **Target Network**       |           |                                  |
| Update frequency         | 2000      | Training steps                   |
| **Episode**              |           |                                  |
| Max steps per episode    | 6000      | Timeout limit                    |
| Save frequency           | 50        | Episodes (save model)            |

---

# 9. 🔄 **Training Process**

## **9.1 Episode Loop Flow**

```
EPISODE i:
├─ 1. Reset Environment
│   └─ state = reset() → shape(26,)
│
├─ 2. Episode Loop (step 1 to max_step):
│   ├─ step_counter += 1
│   ├─ Q_values = model.predict(state)
│   ├─ action = get_action(state)  [ε-greedy]
│   │
│   ├─ Execute Action:
│   │  └─ (next_state, reward, done) = env.step(action)
│   │
│   ├─ Accumulate Score:
│   │  └─ score += reward
│   │
│   ├─ Store Experience:
│   │  └─ replay_buffer.append((state, action, reward, next_state, done))
│   │
│   ├─ Train (jika len(buffer) ≥ 64):
│   │  ├─ mini_batch = random.sample(buffer, 64)
│   │  ├─ y = r + γ·max_a' Q_θ⁻(s', a')
│   │  ├─ L = (y - Q_θ(s,a))²
│   │  ├─ Backprop & update weights
│   │  └─ target_update_counter += 1
│   │
│   ├─ Update Target Network (if counter > 2000 && done):
│   │  ├─ θ⁻ ← θ
│   │  └─ target_update_counter = 0
│   │
│   └─ IF done: break
│
├─ 3. Post-Episode:
│   ├─ ε ← max(ε_min, ε·0.999)  [ε decay]
│   ├─ Publish metrics: (score, avg_max_q)
│   └─ IF episode % 50 == 0: save model
│
└─ Next episode
```

## **9.2 ε-Greedy Policy**

Action selection menggunakan probabilistic exploration:

$$\pi(a|s) = \begin{cases}
\text{argmax}_a Q(s,a) & \text{with probability } 1-\epsilon \\
\text{random } a & \text{with probability } \epsilon
\end{cases}$$

**Epsilon Decay Schedule:**

$$\epsilon_t = \max(\epsilon_{min}, \epsilon_0 \cdot \text{decay}^t)$$

**Contoh nilai epsilon saat training:**
```
Episode 1:    ε = 1.00   → 100% random (explore)
Episode 100:  ε = 0.905  → 90.5% random, 9.5% greedy
Episode 500:  ε = 0.606  → 60.6% random, 39.4% greedy
Episode 1000: ε = 0.368  → 36.8% random, 63.2% greedy
Episode 5000: ε = 0.05   → 5% random, 95% greedy (exploit)
```

---

# 10. 📝 **Logging & Monitoring**

## **10.1 Step-Level Logging (Console)**

Setiap step ditampilkan breakdown reward:

```
Step: Rd=1.2345, Rtheta=0.2589, Total=1.4934, Dist=0.7234m, Angle=12.45°, Type=normal
Step: Rd=0.8934, Rtheta=0.3012, Total=1.1946, Dist=0.6341m, Angle=8.23°, Type=normal
...
Step: Rd=0.0, Rtheta=0.5, Total=200.0, Dist=0.0123m, Angle=0.0°, Type=success
```

Dengan:
- $R_d$ = Distance reward
- $R_\theta$ = Angle reward
- Type = "normal" | "success" | "fail"

## **10.2 Episode-Level Logging (Console)**

Setelah episode selesai:

```
Episode: 1 score: 85.234 memory length: 1524 epsilon: 0.999
Episode: 2 score: 92.567 memory length: 3045 epsilon: 0.998
...
Episode: 50 score: 156.789 memory length: 65432 epsilon: 0.951
[Model saved at: /path/stage1_episode50.h5]
```

## **10.3 TensorBoard Logging**

Metrik yang dicatat untuk monitoring:

- **dqn_reward**: Total reward per episode
- **avg_max_q**: Average maximum Q-value
- **loss**: Model training loss
- **epsilon**: Current exploration rate

Visualisasi dengan:
```bash
tensorboard --logdir ~/turtlebot3_dqn_logs/gradient_tape/
```

## **10.4 ROS2 Publishers**

| Topic       | Type                | Frekuensi    | Isi                    |
|-------------|-------------------|--------------|------------------------|
| `/get_action` | Float32MultiArray | Per step    | [action, score, reward] |
| `/result`     | Float32MultiArray | Per episode | [total_score, avg_q]   |

---

# 11. 📈 **Performance Metrics**

### **Success Metrics**

* Success rate
* Collision rate
* Average reward per episode
* Average steps to goal

### **Learning Metrics**

* Loss convergence
* Average max Q-value
* Epsilon schedule

### **Navigation Metrics**

* Path efficiency
* Smoothness (berbasis LiDAR)

---

---

# 11. 📈 **Performance Metrics**

## **11.1 Success Metrics**

Metrik evaluasi keberhasilan training:

- **Success Rate**: Persentase episode yang mencapai goal
  
  $$\text{Success Rate} = \frac{\text{Episode yang mencapai goal}}{\text{Total episode}} \times 100\%$$

- **Collision Rate**: Persentase episode yang tabrakan
  
  $$\text{Collision Rate} = \frac{\text{Episode yang tabrakan}}{\text{Total episode}} \times 100\%$$

- **Average Reward per Episode**: Rata-rata total reward

  $$\bar{R} = \frac{1}{N} \sum_{i=1}^{N} R_i$$

- **Average Steps to Goal**: Rata-rata langkah untuk mencapai goal
  
  $$\bar{T} = \frac{1}{N_{success}} \sum_{i \in \text{success}} T_i$$

## **11.2 Learning Metrics**

Metrik untuk mengukur kualitas training:

- **Loss Convergence**: Mean Squared Error menurun seiring epoch
- **Average Max Q-value**: $\bar{Q}_{\max} = \frac{1}{N} \sum_{i=1}^{N} \max_a Q(s_i, a)$
- **Epsilon Schedule**: Decay dari 1.0 menjadi $\epsilon_{min}$

## **11.3 Navigation Metrics**

Metrik performa navigasi:

- **Path Efficiency**: $\eta = \frac{d_{direct}}{d_{traveled}} \times 100\%$
- **Smoothness**: Varians angular velocity
- **Obstacle Avoidance**: Minimum distance to obstacle

---

# 12. 🔧 **Tuning Tips**

### **Masalah: Robot Sering Tabrakan**

**Solusi:**
```python
# Naikkan penalti obstacle
self.fail_penalty = -150  # dari -100

# Turunkan kecepatan linear
linear_velocity = 0.15  # dari 0.2

# Naikkan batch size
self.batch_size = 128  # dari 64
```

### **Masalah: Training Converge Lambat**

**Solusi:**
```python
# Naikkan learning rate
self.learning_rate = 0.001  # dari 0.0006

# Gunakan LeakyReLU
from tensorflow.keras.layers import LeakyReLU
model.add(Dense(512))
model.add(LeakyReLU(alpha=0.1))

# Naikkan reward scale
reward *= 1.5
```

### **Masalah: Robot Tidak Konsisten**

**Solusi:**
```python
# Perbesar minimum replay memory
self.min_replay_memory_size = 256  # dari 64

# Turunkan epsilon minimum
self.epsilon_min = 0.02  # dari 0.05

# Naikkan update frequency target network
self.update_target_after = 1000  # dari 2000
```

---

# 13. 🚀 **Usage Guide**

## **13.1 Setup Environment**

```bash
cd ~/turtlebot3_ws
colcon build --symlink-install
source install/setup.bash
```

## **13.2 Launch Gazebo Simulator**

```bash
ros2 launch turtlebot3_dqn dqn_stage2.launch.py
```

## **13.3 Training dari Awal**

```bash
ros2 run turtlebot3_dqn dqn_agent 2 3000
```

Parameter:
- `2` = stage number (stage 1 - 4)
- `3000` = max episodes

## **13.4 Menggunakan Pre-trained Model**

Edit di `dqn_agent.py`:
```python
self.load_model = True
self.load_episode = 1950
self.train_mode = True  # Set False untuk evaluation only
```

## **13.5 Evaluation Mode (Tanpa Training)**

```python
# Di dqn_agent.py
self.train_mode = False
self.epsilon = 0.0  # Pure greedy (no exploration)
self.load_model = True
self.load_episode = 4000
```

---

# 14. 📚 **References**

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. ROBOTIS TurtleBot3 Machine Learning. https://github.com/ROBOTIS-GIT/turtlebot3_machine_learning
3. TensorFlow Keras API Documentation. https://www.tensorflow.org/api_docs/python/tf/keras

---

# 15. 👥 **Authors & Contributors**

**Implementation:** Muhammad Jundi Al Ghifari
**Based on:** ROBOTIS TurtleBot3 DQN Framework
**Last Updated:** December 2025
**License:** Apache 2.0

