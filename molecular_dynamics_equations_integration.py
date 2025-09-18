import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- paramètres physiques ---
M = 1.0
temperature = 2.0

# potentiel
def V(q):
  #return(q**2/2) # autre exemple possible
  return (q**2-1)**2/2

# force
def F(q):
    return -2*q*(q**2-1)

# energie cinetique
def W(p):
    return (p**2/2*M)

def euler_explicite(q, p, force, dt, gamma=None):
    p1 = p + F(q)*dt
    q1 = q + 1/M*p*dt
    return q1, p1

def verlet(q, p, force, dt, gamma=None): 
    p2 = p + dt/2 * F(q) #p2 correspond à p[n+1/2]
    q1 = q + dt * 1/M  * p2
    p1 = p2 + dt/2 * F(q1)
    return q1, p1


def langevin(q, p, force, dt, gamma): # gamma = pour langevin
    # bruit gaussien
    eta = np.random.randn()

    p4 = p - gamma * p * dt + np.sqrt(2*gamma*M*temperature*dt)*eta #p4 correspond à p[n+1/4]
    p2 = p4 + dt/2 * force(q) 
    q1 = q + dt * 1/M  * p2
    p1 = p2 + dt/2 * force(q1)
    return q1, p1

def film(q0, p0, force, n_steps, dt, gamma, schema): # animation
    q, p = q0, p0
    t = 0

    fig, ax = plt.subplots()

    xlim = 3.0
    X = np.linspace(-xlim, xlim, 400)

    courbe_potentiel, = ax.plot(X, V(X), color='black')
    atom, = ax.plot([q0], [V(q0)], 'o', ms=12, color='red')

    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(0.0, 5.0)

    energy_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

    def init():
        atom.set_data([], [])
        energy_text.set_text('')
        return atom, energy_text

    def animate(frame):
        nonlocal q, p, force, t, dt
        q, p = schema(q, p, force, dt, gamma)
        t += dt

        atom.set_data([q], [V(q)])

        total_energy = V(q) + W(p)
        energy_text.set_text(f'H = {total_energy:.4f}, t = {t:.2f}')

        return atom, energy_text

    ani = animation.FuncAnimation(
        fig,
        animate,
        frames=n_steps,
        init_func=init,
        interval=20,
        blit=True,
        repeat=False
    )
    plt.show()
    return ani

# paramètres de simulation
dt = 0.05
n_steps = 250000
gamma = 1.0

# conditions initiales
q0 = 0.0
sigma_p = np.sqrt(temperature * M)
p0 = np.random.randn() * sigma_p

#----------choix du modèle ----------
mon_schema = langevin #choisir le schéma d'intégration à utiliser

# simulation
ani = film(q0, p0, F, n_steps, dt, gamma, mon_schema)

# tracé de l'énergie au cours du temps 
q_vals = [q0]
p_vals = [p0]
q, p = q0, p0
for _ in range(n_steps):
    q, p = mon_schema(q, p, F, dt, gamma)
    q_vals.append(q)
    p_vals.append(p)
time = np.linspace(0, n_steps*dt, n_steps+1)
q_arr = np.array(q_vals)
p_arr = np.array(p_vals)

plt.figure(figsize=(6,4))
plt.plot(time, V(q_arr) + 0.5 * p_arr**2, color="black", label="énergie totale")
plt.plot(time, 0.5 * p_arr**2, color="red", label="énergie cinétique")
plt.plot(time, V(q_arr), color="blue", label="énergie potentielle")
plt.legend()
plt.title("énergie du système au cours du temps")
plt.xlabel('Temps')
plt.ylabel('Energie')
plt.show()

# tracé de l'histogramme de répartition des positions
plt.hist(q_arr,bins=500,density=True)
plt.show()