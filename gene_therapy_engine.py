import numpy as np
np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil, os

# ── Parameters ───────────────────────────────────────────────────────────────
AAV_SEROTYPES = ['AAV1','AAV2','AAV5','AAV6','AAV8','AAV9','AAVrh10','AAV-PHP.B']
TISSUES = ['Liver','Muscle','Brain','Eye','Heart','Lung','Kidney','Spleen']
N_SEROTYPES = len(AAV_SEROTYPES)
N_TISSUES = len(TISSUES)

# ── AAV tropism scoring ───────────────────────────────────────────────────────
# Transduction efficiency (0-1) for each serotype × tissue
tropism_matrix = np.array([
    # Liver  Muscle  Brain   Eye    Heart  Lung   Kidney Spleen
    [0.60,   0.70,   0.20,   0.10,  0.50,  0.30,  0.40,  0.35],  # AAV1
    [0.40,   0.50,   0.30,   0.80,  0.40,  0.20,  0.30,  0.45],  # AAV2
    [0.30,   0.40,   0.60,   0.70,  0.30,  0.50,  0.20,  0.25],  # AAV5
    [0.50,   0.80,   0.25,   0.30,  0.70,  0.40,  0.35,  0.40],  # AAV6
    [0.90,   0.60,   0.30,   0.20,  0.80,  0.35,  0.50,  0.55],  # AAV8
    [0.70,   0.65,   0.85,   0.25,  0.75,  0.60,  0.45,  0.65],  # AAV9
    [0.65,   0.55,   0.90,   0.30,  0.60,  0.45,  0.40,  0.50],  # AAVrh10
    [0.45,   0.50,   0.95,   0.20,  0.55,  0.40,  0.35,  0.45],  # AAV-PHP.B
])
tropism_matrix += np.random.normal(0, 0.03, tropism_matrix.shape)
tropism_matrix = np.clip(tropism_matrix, 0, 1)

# ── CRISPR off-target prediction (Cas-OFFinder style) ────────────────────────
N_GUIDES = 20
guide_lengths = 20  # nt
# Mismatch tolerance: off-target sites per mismatch count
mismatch_counts = np.arange(0, 6)
# Exponential increase in off-targets with mismatches
off_target_sites = np.array([1, 3, 12, 45, 180, 720])  # approximate
off_target_noise = off_target_sites * np.random.lognormal(0, 0.2, len(mismatch_counts))

# Per-guide off-target scores
guide_specificity = np.random.beta(5, 2, N_GUIDES)  # higher = more specific
guide_on_target   = np.random.beta(4, 2, N_GUIDES)

# ── Base editing efficiency ───────────────────────────────────────────────────
# A→G (ABE) and C→T (CBE) editing across positions 1-20
positions = np.arange(1, 21)
# Editing window: positions 4-8 (1-indexed)
window_mask = (positions >= 4) & (positions <= 8)

abe_efficiency = np.zeros(20)
abe_efficiency[window_mask] = np.random.beta(6, 2, window_mask.sum()) * 0.85
abe_efficiency[~window_mask] = np.random.beta(1, 8, (~window_mask).sum()) * 0.15

cbe_efficiency = np.zeros(20)
cbe_efficiency[window_mask] = np.random.beta(5, 2, window_mask.sum()) * 0.80
cbe_efficiency[~window_mask] = np.random.beta(1, 8, (~window_mask).sum()) * 0.12

# ── Prime editing pegRNA design scoring ──────────────────────────────────────
N_PEGRNA = 30
pegrna_scores = np.random.beta(3, 3, N_PEGRNA)
# Factors: RT template length, PBS length, spacer GC content
rt_length = np.random.randint(10, 40, N_PEGRNA)
pbs_length = np.random.randint(8, 20, N_PEGRNA)
gc_content = np.random.uniform(0.3, 0.7, N_PEGRNA)
pegrna_efficiency = 0.4*pegrna_scores + 0.2*(rt_length/40) + 0.2*(pbs_length/20) + 0.2*gc_content

# ── Therapeutic window ────────────────────────────────────────────────────────
on_target_eff  = guide_on_target
off_target_eff = 1 - guide_specificity
therapeutic_window = on_target_eff / (off_target_eff + 0.01)

# ── Delivery efficiency modeling ──────────────────────────────────────────────
doses = np.logspace(9, 14, 50)  # vg/kg
# Dose-response for liver transduction (AAV8)
def delivery_model(dose, Emax=0.95, EC50=1e11, n=1.5):
    return Emax * dose**n / (EC50**n + dose**n)
liver_transduction = delivery_model(doses)
brain_transduction = delivery_model(doses, Emax=0.85, EC50=5e12)

# ── Editing outcome distribution ──────────────────────────────────────────────
outcomes = ['Precise Edit','Indel','No Edit','Bystander Edit']
outcome_fractions = np.array([0.45, 0.25, 0.20, 0.10])
outcome_fractions += np.random.dirichlet(np.ones(4)*5) * 0.1
outcome_fractions /= outcome_fractions.sum()

# ── Key results ──────────────────────────────────────────────────────────────
best_serotype_liver = AAV_SEROTYPES[np.argmax(tropism_matrix[:, 0])]
best_serotype_brain = AAV_SEROTYPES[np.argmax(tropism_matrix[:, 2])]
mean_abe_window = abe_efficiency[window_mask].mean()
mean_cbe_window = cbe_efficiency[window_mask].mean()
best_guide = np.argmax(therapeutic_window)
best_pegrna = np.argmax(pegrna_efficiency)

# ── Dashboard ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('Gene Therapy Engine — AAV Tropism, CRISPR & Base Editing Dashboard',
             color='white', fontsize=16, fontweight='bold', y=0.98)

COLORS = ['#58a6ff','#3fb950','#f78166','#d2a8ff','#ffa657','#79c0ff','#56d364','#ff7b72']

# Panel 1: AAV tropism heatmap
ax = axes[0, 0]; ax.set_facecolor('#161b22')
im = ax.imshow(tropism_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
cb = plt.colorbar(im, ax=ax, label='Transduction Efficiency')
cb.ax.yaxis.label.set_color('white'); cb.ax.tick_params(colors='white')
ax.set_xticks(range(N_TISSUES)); ax.set_xticklabels(TISSUES, color='white', rotation=30, fontsize=8)
ax.set_yticks(range(N_SEROTYPES)); ax.set_yticklabels(AAV_SEROTYPES, color='white', fontsize=9)
ax.set_title('AAV Serotype Tropism Heatmap', color='white', fontweight='bold')
ax.tick_params(colors='white')
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 2: Off-target site distribution
ax = axes[0, 1]; ax.set_facecolor('#161b22')
ax.bar(mismatch_counts, off_target_noise, color=COLORS[:len(mismatch_counts)],
       alpha=0.85, edgecolor='#30363d')
ax.set_xlabel('Number of Mismatches', color='white')
ax.set_ylabel('Off-Target Sites', color='white')
ax.set_title('CRISPR Off-Target Site Distribution', color='white', fontweight='bold')
ax.set_yscale('log')
ax.tick_params(colors='white')
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 3: Base editing efficiency
ax = axes[0, 2]; ax.set_facecolor('#161b22')
ax.bar(positions - 0.2, abe_efficiency*100, 0.4, label='ABE (A→G)', color='#58a6ff', alpha=0.85, edgecolor='#30363d')
ax.bar(positions + 0.2, cbe_efficiency*100, 0.4, label='CBE (C→T)', color='#f78166', alpha=0.85, edgecolor='#30363d')
ax.axvspan(3.5, 8.5, alpha=0.15, color='#ffa657', label='Editing window (4-8)')
ax.set_xlabel('Protospacer Position', color='white'); ax.set_ylabel('Editing Efficiency (%)', color='white')
ax.set_title('Base Editing Efficiency', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 4: Prime editing pegRNA score
ax = axes[1, 0]; ax.set_facecolor('#161b22')
sorted_pe = np.argsort(pegrna_efficiency)[::-1]
ax.bar(range(N_PEGRNA), pegrna_efficiency[sorted_pe], color='#3fb950', alpha=0.85, edgecolor='#30363d')
ax.axhline(pegrna_efficiency.mean(), color='#ffa657', ls='--', lw=2,
           label=f'Mean={pegrna_efficiency.mean():.2f}')
ax.set_xlabel('pegRNA Rank', color='white'); ax.set_ylabel('pegRNA Efficiency Score', color='white')
ax.set_title('Prime Editing pegRNA Design Scores', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 5: Therapeutic window
ax = axes[1, 1]; ax.set_facecolor('#161b22')
sc = ax.scatter(on_target_eff, off_target_eff, c=therapeutic_window, cmap='RdYlGn',
                s=60, alpha=0.8, vmin=0, vmax=therapeutic_window.max())
cb = plt.colorbar(sc, ax=ax, label='Therapeutic Window')
cb.ax.yaxis.label.set_color('white'); cb.ax.tick_params(colors='white')
ax.scatter(on_target_eff[best_guide], off_target_eff[best_guide],
           color='white', s=200, marker='*', zorder=5, label='Best guide')
ax.set_xlabel('On-Target Efficiency', color='white'); ax.set_ylabel('Off-Target Efficiency', color='white')
ax.set_title('Therapeutic Window', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 6: Mismatch tolerance
ax = axes[1, 2]; ax.set_facecolor('#161b22')
ax.scatter(guide_specificity, guide_on_target, c=therapeutic_window, cmap='plasma', s=60, alpha=0.8)
ax.set_xlabel('Guide Specificity Score', color='white'); ax.set_ylabel('On-Target Efficiency', color='white')
ax.set_title('Guide RNA Specificity vs Efficiency', color='white', fontweight='bold')
ax.tick_params(colors='white')
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 7: Tissue specificity (delivery model)
ax = axes[2, 0]; ax.set_facecolor('#161b22')
ax.semilogx(doses, liver_transduction*100, color='#58a6ff', lw=2.5, label='Liver (AAV8)')
ax.semilogx(doses, brain_transduction*100, color='#d2a8ff', lw=2.5, label='Brain (AAV9)')
ax.set_xlabel('Dose (vg/kg)', color='white'); ax.set_ylabel('Transduction Efficiency (%)', color='white')
ax.set_title('Delivery Efficiency Modeling', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 8: Editing outcome distribution
ax = axes[2, 1]; ax.set_facecolor('#161b22')
wedge_colors = ['#3fb950','#f78166','#58a6ff','#ffa657']
wedges, texts, autotexts = ax.pie(outcome_fractions, labels=outcomes, colors=wedge_colors,
                                   autopct='%1.1f%%', startangle=90,
                                   textprops={'color': 'white', 'fontsize': 9})
for at in autotexts: at.set_color('white')
ax.set_title('Editing Outcome Distribution', color='white', fontweight='bold')

# Panel 9: Summary
ax = axes[2, 2]; ax.set_facecolor('#161b22'); ax.axis('off')
ax.set_title('Summary Statistics', color='white', fontweight='bold')
summary_lines = [
    ('AAV Serotypes', f'{N_SEROTYPES}'),
    ('Tissues Profiled', f'{N_TISSUES}'),
    ('Best Liver Serotype', best_serotype_liver),
    ('Best Brain Serotype', best_serotype_brain),
    ('ABE Window Efficiency', f'{mean_abe_window*100:.1f}%'),
    ('CBE Window Efficiency', f'{mean_cbe_window*100:.1f}%'),
    ('pegRNAs Designed', f'{N_PEGRNA}'),
    ('Best pegRNA Score', f'{pegrna_efficiency.max():.3f}'),
    ('Best Guide TW', f'{therapeutic_window[best_guide]:.1f}x'),
]
for idx, (k, v) in enumerate(summary_lines):
    ax.text(0.05, 0.88 - idx*0.10, k, color='#8b949e', fontsize=10, transform=ax.transAxes)
    ax.text(0.65, 0.88 - idx*0.10, v, color='#58a6ff', fontsize=10, fontweight='bold', transform=ax.transAxes)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/mnt/shared-workspace/shared/gene_therapy_engine_dashboard.png',
            dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()
shutil.copy(__file__, '/mnt/shared-workspace/shared/gene_therapy_engine.py')

print("=== GeneTherapyEngine Key Results ===")
print(f"AAV serotypes: {N_SEROTYPES}, Tissues: {N_TISSUES}")
print(f"Best liver serotype: {best_serotype_liver} ({tropism_matrix[np.argmax(tropism_matrix[:,0]),0]:.2f})")
print(f"Best brain serotype: {best_serotype_brain} ({tropism_matrix[np.argmax(tropism_matrix[:,2]),2]:.2f})")
print(f"ABE editing window efficiency: {mean_abe_window*100:.1f}%")
print(f"CBE editing window efficiency: {mean_cbe_window*100:.1f}%")
print(f"Best pegRNA efficiency: {pegrna_efficiency.max():.3f}")
print(f"Best guide therapeutic window: {therapeutic_window[best_guide]:.1f}x")
print(f"Precise edit fraction: {outcome_fractions[0]*100:.1f}%")
print("Dashboard saved.")
