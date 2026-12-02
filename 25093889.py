from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import statsmodels.api as sm

root = Path(__file__).resolve().parent
output = root / 'titanic_figures'
output.mkdir(exist_ok=True)
df = pd.read_csv(root / 'Titanic-Dataset.csv')

ink = '#263238'
muted = '#526474'
blue = '#287D8E'
red = '#C44E32'
colours = ['#287D8E', '#C44E32', '#7864A8', '#B47B18']
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 11,
    'axes.titlesize': 15, 'axes.titleweight': 'bold',
    'axes.labelsize': 11, 'axes.labelpad': 7,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 9, 'legend.frameon': False,
    'text.color': ink, 'axes.labelcolor': ink,
    'xtick.color': ink, 'ytick.color': ink,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#AAB4BE', 'axes.linewidth': 0.8,
    'axes.axisbelow': True, 'grid.color': '#DCE3E8',
    'grid.linewidth': 0.7, 'grid.linestyle': '--',
    'figure.dpi': 150, 'savefig.dpi': 300,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'figure.constrained_layout.use': True
})

print('DATA QUALITY')
print(f'Passenger records: {len(df)}; duplicate rows: {df.duplicated().sum()}')
print(df.isna().sum().to_string())

# Survival rates compare passenger classes and recorded sex.
survival = df.groupby(['Pclass', 'Sex'])['Survived'].agg(['mean', 'size', 'sum'])
print('\nSURVIVAL BY CLASS AND SEX\n', survival.to_string())
fig, ax = plt.subplots(figsize=(8.0, 3.3))
x = np.arange(3)
for sex, offset, colour in [('male', -0.19, blue), ('female', 0.19, red)]:
    group = survival.xs(sex, level='Sex').reindex([1, 2, 3])
    bars = ax.bar(x + offset, group['mean'] * 100, width=0.34,
                  color=colour, label=sex.capitalize(), zorder=3)
    ax.bar_label(bars, labels=[f'{v:.1%}\nn={n}' for v, n in zip(group['mean'], group['size'])],
                 padding=3, fontsize=9, linespacing=1.15)
ax.set_title('Survival by passenger class and sex', loc='left', pad=10)
ax.set_xticks(x, ['First', 'Second', 'Third'])
ax.set_xlabel('Passenger class')
ax.set_ylabel('Survived (%)')
ax.set_ylim(0, 125)
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(100))
ax.legend(loc='upper right', ncol=2)
ax.grid(axis='y')
ax.tick_params(length=0)
ax.spines['left'].set_visible(False)
fig.savefig(output / 'figure_1_survival.png', bbox_inches='tight')
plt.close(fig)

# Fare distributions retain zero fares and use a disclosed nonlinear scale.
fare_groups = [df.loc[df.Pclass.eq(c), 'Fare'].dropna() for c in [1, 2, 3]]
print('\nFARE BY CLASS\n', df.groupby('Pclass').Fare.describe().to_string())
fig, ax = plt.subplots(figsize=(8.0, 3.4))
box = ax.boxplot(fare_groups, vert=False, positions=[3, 2, 1], widths=0.48,
                 patch_artist=True, showfliers=True,
                 medianprops={'color': 'white', 'linewidth': 2.2},
                 whiskerprops={'color': muted}, capprops={'color': muted},
                 flierprops={'marker': 'o', 'markersize': 3, 'markerfacecolor': 'none',
                             'markeredgecolor': muted, 'alpha': 0.65})
for patch, colour in zip(box['boxes'], [blue, '#B47B18', '#7864A8']):
    patch.set_facecolor(colour)
    patch.set_edgecolor(colour)
for y, values in zip([3, 2, 1], fare_groups):
    ax.annotate(f'Median £{values.median():.2f}', (values.median(), y),
                xytext=(0, 17), textcoords='offset points', ha='center',
                fontsize=9, color=ink)
ax.set_title('Recorded fare distributions by passenger class', loc='left', pad=10)
ax.set_xscale('symlog', linthresh=5)
ax.set_xticks([0, 5, 10, 20, 50, 100, 200, 500])
ax.xaxis.set_major_formatter(mticker.StrMethodFormatter('{x:g}'))
ax.xaxis.set_minor_locator(mticker.NullLocator())
ax.set_xlim(0, 650)
ax.set_ylim(0.5, 3.55)
ax.set_yticks([3, 2, 1], [f'First (n={len(fare_groups[0])})',
                            f'Second (n={len(fare_groups[1])})',
                            f'Third (n={len(fare_groups[2])})'])
ax.set_xlabel('Recorded fare (£; linear to £5, logarithmic above)')
ax.grid(axis='x')
ax.tick_params(length=0)
ax.spines['left'].set_visible(False)
fig.savefig(output / 'figure_2_fares.png', bbox_inches='tight')
plt.close(fig)

# Complete age records are clustered using standardised age and log-transformed fare.
cluster_data = df.dropna(subset=['Age', 'Fare']).copy()
features = pd.DataFrame({'Age': cluster_data.Age, 'LogFare': np.log1p(cluster_data.Fare)})
scaler = StandardScaler()
scaled = scaler.fit_transform(features)
ks = np.arange(2, 9)
inertias, silhouettes = [], []
for k in ks:
    candidate = KMeans(n_clusters=int(k), n_init=30, random_state=42).fit(scaled)
    inertias.append(candidate.inertia_)
    silhouettes.append(silhouette_score(scaled, candidate.labels_))
evaluation = pd.DataFrame({'k': ks, 'Inertia': inertias, 'Silhouette': silhouettes})
print('\nCLUSTER EVALUATION\n', evaluation.to_string(index=False))

# Four clusters balance the elbow and silhouette evidence against interpretability.
k = 4
model = KMeans(n_clusters=k, n_init=30, random_state=42).fit(scaled)
centres = scaler.inverse_transform(model.cluster_centers_)
centres[:, 1] = np.expm1(centres[:, 1])
order = np.argsort(centres[:, 0])
remap = np.empty(k, dtype=int)
remap[order] = np.arange(k)
centres = centres[order]
cluster_data['Cluster'] = remap[model.labels_] + 1
new = pd.DataFrame({'Age': [8, 27, 30, 53], 'Fare': [25, 10, 90, 30]},
                   index=['P1', 'P2', 'P3', 'P4'])
new_features = pd.DataFrame({'Age': new.Age, 'LogFare': np.log1p(new.Fare)})
new['Cluster'] = remap[model.predict(scaler.transform(new_features))] + 1
print('\nCLUSTER PROFILES (centre fare is inverse-log transformed)')
for j in range(k):
    group = cluster_data[cluster_data.Cluster.eq(j + 1)]
    print(f'C{j+1}: n={len(group)}, centre age={centres[j,0]:.2f}, centre fare={centres[j,1]:.2f}, '
          f'median fare={group.Fare.median():.2f}, survival={group.Survived.mean():.1%}')
print('\nHYPOTHETICAL CLUSTER PREDICTIONS\n', new.to_string())

fig = plt.figure(figsize=(8.0, 5.7))
gs = fig.add_gridspec(2, 2, width_ratios=[2.25, 1], height_ratios=[1, 1])
ax = fig.add_subplot(gs[:, 0])
ax_e = fig.add_subplot(gs[0, 1])
ax_s = fig.add_subplot(gs[1, 1])
fig.suptitle('Passenger profiles and selection of cluster count', fontsize=15, fontweight='bold')
for j, colour in enumerate(colours):
    group = cluster_data[cluster_data.Cluster.eq(j + 1)]
    ax.scatter(group.Age, group.Fare, s=17, color=colour, alpha=0.68,
               linewidths=0, label=f'C{j+1} (n={len(group)})')
    ax.scatter(*centres[j], s=125, marker='X', color=colour, edgecolor=ink,
               linewidth=1.0, zorder=5)
for label, row in new.iterrows():
    colour = colours[int(row.Cluster)-1]
    ax.scatter(row.Age, row.Fare, marker='D', s=85, color=colour,
               edgecolor=ink, linewidth=1.2, zorder=6)
    ax.annotate(label, (row.Age, row.Fare), xytext=(5, 7), textcoords='offset points',
                fontsize=9, fontweight='bold', color=ink, zorder=7,
                bbox={'facecolor':'white', 'edgecolor':'none', 'pad':0.8, 'alpha':0.9})
ax.set_yscale('symlog', linthresh=5)
ax.set_yticks([0, 5, 10, 20, 50, 100, 200, 500])
ax.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:g}'))
ax.yaxis.set_minor_locator(mticker.NullLocator())
ax.set_ylim(0, 750)
ax.set_xlim(-3, 85)
ax.set_xlabel('Age (years)')
ax.set_ylabel('Recorded fare (£; symlog above £5)')
ax.grid(axis='both', alpha=0.8)
handles, labels = ax.get_legend_handles_labels()
handles += [Line2D([0],[0], marker='X', color='none', markerfacecolor='white',
                   markeredgecolor=ink, markersize=8, label='Cluster centre'),
            Line2D([0],[0], marker='D', color='none', markerfacecolor='white',
                   markeredgecolor=ink, markersize=7, label='Predicted passenger')]
ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.16),
          ncol=2, fontsize=9, columnspacing=1.2)
ax.set_title('A  |  K-means profiles', loc='left', fontsize=11)
ax_e.plot(ks, inertias, 'o-', color=blue, linewidth=1.7, markersize=4)
ax_e.scatter(k, inertias[list(ks).index(k)], color=red, s=50, zorder=4)
ax_e.axvline(k, color=red, linestyle=':', linewidth=1)
ax_e.set_title('B  |  Elbow', loc='left', fontsize=11)
ax_e.set_ylabel('Inertia')
ax_e.set_xticks(ks)
ax_e.grid(axis='y')
ax_s.plot(ks, silhouettes, 'o-', color=blue, linewidth=1.7, markersize=4)
ax_s.scatter(k, silhouettes[list(ks).index(k)], color=red, s=50, zorder=4)
ax_s.axvline(k, color=red, linestyle=':', linewidth=1)
ax_s.set_title('C  |  Silhouette', loc='left', fontsize=11)
ax_s.set_ylabel('Mean score')
ax_s.set_xlabel('Number of clusters (k)')
ax_s.set_xticks(ks)
ax_s.yaxis.set_major_locator(mticker.MaxNLocator(4))
ax_s.grid(axis='y')
fig.savefig(output / 'figure_3_clusters.png', bbox_inches='tight')
plt.close(fig)

# Ticket-level fitting avoids repeated fare records for shared tickets.
tickets = df.groupby('Ticket').agg(
    GroupSize=('PassengerId','size'), Fare=('Fare','first'),
    Pclass=('Pclass','first'), ClassCount=('Pclass','nunique'),
    FareCount=('Fare','nunique'))
fit_data = tickets.loc[(tickets.Pclass == 3) & (tickets.ClassCount == 1) &
                       (tickets.FareCount == 1) & (tickets.Fare > 0)].copy()
x_fit = fit_data.GroupSize.astype(float)
y_fit = fit_data.Fare.astype(float)
X = sm.add_constant(x_fit, has_constant='add')

# Inverse-square weights allow absolute fare variability to increase with group size.
fit = sm.WLS(y_fit, X, weights=1/x_fit**2).fit()
yhat = fit.predict(X)
rmse = np.sqrt(np.mean((y_fit-yhat)**2))
raw_r2 = 1 - np.sum((y_fit-yhat)**2)/np.sum((y_fit-y_fit.mean())**2)
print('\nTHIRD-CLASS TICKET FIT')
print(fit_data.groupby('GroupSize').Fare.agg(['size','mean','std']).to_string())
print(f'Independent ticket records: {len(fit_data)}')
print(f'Fare = {fit.params.iloc[0]:.4f} + {fit.params.iloc[1]:.4f} * group size')
print(f'Weighted R²={fit.rsquared:.4f}; unweighted R²={raw_r2:.4f}; RMSE=£{rmse:.3f}')
print(f'Slope 95% CI: {fit.conf_int().iloc[1].to_list()}')
print('Scaled residual SD by size:')
print(((y_fit-yhat)/x_fit).groupby(x_fit).std().to_string())

grid = np.linspace(x_fit.min(), x_fit.max(), 250)
grid_X = pd.DataFrame({'const': 1.0, 'GroupSize': grid})
band = fit.get_prediction(grid_X, weights=1/grid**2).summary_frame(alpha=0.05)
px = np.array([2., 4., 6.])
pred_X = pd.DataFrame({'const': 1.0, 'GroupSize': px})
pred = fit.get_prediction(pred_X, weights=1/px**2).summary_frame(alpha=0.05)
print('\nFITTING PREDICTIONS (95% intervals; approximate)\n',
      pred.assign(GroupSize=px).to_string(index=False))

fig, ax = plt.subplots(figsize=(8.0, 4.5))
ax.scatter(x_fit, y_fit, s=20, color=blue, alpha=0.45, linewidths=0,
           label=f'Observed tickets (n={len(fit_data)})', zorder=2)
ax.fill_between(grid, band.mean_ci_lower.to_numpy(), band.mean_ci_upper.to_numpy(),
                color='#A9D3DB', alpha=0.85, label='95% mean confidence interval', zorder=1)
ax.plot(grid, band['mean'].to_numpy(), color='#15596A', linewidth=2.3,
        label='Weighted linear fit', zorder=3)
means = pred['mean'].to_numpy()
errors = np.vstack([means-pred.obs_ci_lower.to_numpy(), pred.obs_ci_upper.to_numpy()-means])
ax.errorbar(px, means, yerr=errors, fmt='D', color=red, ecolor=red,
            markersize=6, capsize=4, elinewidth=1.4,
            label='Predicted fare (95% prediction interval)', zorder=4)
for i, (a,b) in enumerate(zip(px, means), 1):
    ax.annotate(f'P{i}: £{b:.1f}', (a,b), xytext=(8,-12), textcoords='offset points',
                color=red, fontsize=9, fontweight='bold',
                bbox={'facecolor':'white','edgecolor':'none','pad':0.6,'alpha':0.9})
ax.set_title('Third-class fare fitting by sampled ticket group size', loc='left', pad=10)
ax.set_xlabel('Number of sampled passengers sharing a ticket')
ax.set_ylabel('Recorded ticket fare (£)')
ax.set_xticks(np.arange(1, int(x_fit.max())+1))
ax.set_xlim(0.6, x_fit.max()+0.5)
ax.set_ylim(min(0, pred.obs_ci_lower.min()-3), max(y_fit.max(), pred.obs_ci_upper.max())+8)
ax.grid(axis='y')
ax.tick_params(length=0)
ax.spines['left'].set_visible(False)
ax.legend(loc='upper left', fontsize=9)
ax.text(0.98, 0.04, f'Fare = {fit.params.iloc[0]:.2f} + {fit.params.iloc[1]:.2f} × size\n'
        f'Weighted R² = {fit.rsquared:.3f}  |  RMSE = £{rmse:.2f}',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color=ink,
        bbox={'facecolor':'white','edgecolor':'#DCE3E8','pad':5})
fig.savefig(output / 'figure_4_fitting.png', bbox_inches='tight')
plt.close(fig)

