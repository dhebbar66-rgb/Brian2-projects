# ============================================================
# PROJECT 1: SINGLE NEURON SIMULATION
# File: single_neuron.py
# ============================================================

from brian2 import *
import matplotlib.pyplot as plt

prefs.codegen.target = "numpy"

start_scope()

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

tau = 10 * ms   # membrane time constant

# ------------------------------------------------------------
# Neuron Equation
# dv/dt = rate of voltage change
# ------------------------------------------------------------

eqs = '''
dv/dt = (1 - v)/tau : 1
'''

# ------------------------------------------------------------
# Create neuron
# ------------------------------------------------------------

G = NeuronGroup(
    1,
    eqs,
    threshold='v > 0.8',
    reset='v = 0',
    method='exact'
)

# Initial membrane voltage
G.v = 0

# ------------------------------------------------------------
# Monitor voltage
# ------------------------------------------------------------

M = StateMonitor(G, 'v', record=True)

# ------------------------------------------------------------
# Run simulation
# ------------------------------------------------------------

run(50 * ms)

# ------------------------------------------------------------
# Plot results
# ------------------------------------------------------------

plt.figure(figsize=(8,4))
plt.plot(M.t/ms, M.v[0], linewidth=2)

plt.xlabel('Time (ms)')
plt.ylabel('Membrane Voltage')
plt.title('Single Neuron Spiking Activity')

plt.grid(True)

plt.savefig("single_neuron_output.png", dpi=300)
plt.show()

#
# ============================================================
# PROJECT 2: TWO-NEURON SYNAPTIC INTERACTION
# File: two_neuron_synapse.py
# ============================================================

from brian2 import *
import matplotlib.pyplot as plt

prefs.codegen.target = "numpy"

start_scope()

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

tau = 10 * ms

# ------------------------------------------------------------
# Neuron equations
# ------------------------------------------------------------

eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''

# ------------------------------------------------------------
# Create neurons
# ------------------------------------------------------------

G = NeuronGroup(
    2,
    eqs,
    threshold='v > 1',
    reset='v = 0',
    method='exact'
)

# ------------------------------------------------------------
# Inputs
# ------------------------------------------------------------

# Neuron 0 receives external input
# Neuron 1 receives only synaptic input

G.I = [1.5, 0]

# ------------------------------------------------------------
# Synapse
# Neuron 0 --> Neuron 1
# ------------------------------------------------------------

S = Synapses(
    G,
    G,
    on_pre='v_post += 0.5'
)

S.connect(i=0, j=1)

# ------------------------------------------------------------
# Monitor
# ------------------------------------------------------------

M = StateMonitor(G, 'v', record=True)

# ------------------------------------------------------------
# Run simulation
# ------------------------------------------------------------

run(100 * ms)

# ------------------------------------------------------------
# Plot results
# ------------------------------------------------------------

plt.figure(figsize=(9,4))

plt.plot(
    M.t/ms,
    M.v[0],
    label='Pre-synaptic neuron',
    linewidth=2
)

plt.plot(
    M.t/ms,
    M.v[1],
    label='Post-synaptic neuron',
    linewidth=2
)

plt.xlabel('Time (ms)')
plt.ylabel('Membrane Voltage')

plt.title('Synaptic Interaction Between Two Neurons')

plt.legend()
plt.grid(True)

plt.savefig("synaptic_interaction_output.png", dpi=300)
plt.show()

#
# ============================================================
# PROJECT 3: PERSISTENT MEMORY CIRCUIT
# File: persistent_activity.py
# ============================================================

from brian2 import *
import matplotlib.pyplot as plt

prefs.codegen.target = "numpy"

start_scope()

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

N = 20

tau = 20 * ms

Vr = -70 * mV
Vt = -50 * mV
El = -65 * mV

# ------------------------------------------------------------
# Neuron equations
# ------------------------------------------------------------

eqs = '''
dv/dt = (El - v + I)/tau : volt
I : volt
'''

# ------------------------------------------------------------
# Create neuron population
# ------------------------------------------------------------

G = NeuronGroup(
    N,
    eqs,
    threshold='v > Vt',
    reset='v = Vr',
    method='exact'
)

G.v = Vr

# ------------------------------------------------------------
# External stimulus
# ------------------------------------------------------------

G.I = 0 * mV

# Stimulate first 5 neurons
G.I[:5] = 20 * mV

# ------------------------------------------------------------
# Recurrent synaptic connections
# ------------------------------------------------------------

S = Synapses(
    G,
    G,
    on_pre='v_post += 2*mV'
)

S.connect(p=0.3)

# ------------------------------------------------------------
# Monitors
# ------------------------------------------------------------

voltage_monitor = StateMonitor(G, 'v', record=True)

spike_monitor = SpikeMonitor(G)

# ------------------------------------------------------------
# Run simulation with stimulus
# ------------------------------------------------------------

run(200 * ms)

# Remove external input
G.I = 0 * mV

# Continue simulation
run(300 * ms)

# ------------------------------------------------------------
# Plot membrane potential
# ------------------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(
    voltage_monitor.t/ms,
    voltage_monitor.v[0]/mV,
    linewidth=2
)

plt.xlabel('Time (ms)')
plt.ylabel('Membrane Potential (mV)')

plt.title('Persistent Activity in Recurrent Memory Circuit')

plt.grid(True)

plt.savefig("memory_circuit_voltage.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# Raster plot
# ------------------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(
    spike_monitor.t/ms,
    spike_monitor.i,
    '.k'
)

plt.xlabel('Time (ms)')
plt.ylabel('Neuron Index')

plt.title('Spike Raster Plot of Recurrent Neural Activity')

plt.grid(True)

plt.savefig("memory_circuit_raster.png", dpi=300)
plt.show()

#
# ============================================================
# PROJECT 4: DOPAMINE DEFICIENCY SIMULATION
# File: dopamine_deficiency.py
# ============================================================

from brian2 import *
import matplotlib.pyplot as plt

prefs.codegen.target = "numpy"

start_scope()

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------

tau = 10 * ms

Vr = -70 * mV
Vt = -50 * mV
El = -65 * mV

# ------------------------------------------------------------
# Neuron equations
# ------------------------------------------------------------

eqs = '''
dv/dt = (El - v + I)/tau : volt
I : volt
'''

# ------------------------------------------------------------
# Normal neural population
# ------------------------------------------------------------

normal = NeuronGroup(
    50,
    eqs,
    threshold='v > Vt',
    reset='v = Vr',
    method='exact'
)

# ------------------------------------------------------------
# Dopamine-deficient population
# ------------------------------------------------------------

parkinson = NeuronGroup(
    50,
    eqs,
    threshold='v > Vt',
    reset='v = Vr',
    method='exact'
)

# ------------------------------------------------------------
# Initial membrane voltage
# ------------------------------------------------------------

normal.v = Vr
parkinson.v = Vr

# ------------------------------------------------------------
# External input currents
# Simplified dopamine deficiency approximation
# ------------------------------------------------------------

normal.I = 20 * mV

# Reduced excitation
parkinson.I = 12 * mV

# ------------------------------------------------------------
# Spike monitors
# ------------------------------------------------------------

spike_normal = SpikeMonitor(normal)

spike_parkinson = SpikeMonitor(parkinson)

# ------------------------------------------------------------
# Run simulation
# ------------------------------------------------------------

run(500 * ms)

# ------------------------------------------------------------
# Plot results
# ------------------------------------------------------------

plt.figure(figsize=(12,5))

# Normal activity
plt.subplot(1,2,1)

plt.plot(
    spike_normal.t/ms,
    spike_normal.i,
    '.b'
)

plt.title('Normal Neural Activity')

plt.xlabel('Time (ms)')
plt.ylabel('Neuron Index')

plt.grid(True)

# Parkinsonian activity
plt.subplot(1,2,2)

plt.plot(
    spike_parkinson.t/ms,
    spike_parkinson.i,
    '.r'
)

plt.title('Reduced Excitability Condition')

plt.xlabel('Time (ms)')
plt.ylabel('Neuron Index')

plt.grid(True)

plt.tight_layout()

plt.savefig("dopamine_deficiency_comparison.png", dpi=300)
plt.show()

