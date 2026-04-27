import os
import io
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, redirect, url_for, flash, session
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'kmeans_airline_secret_key'

import tempfile
# Use a temporary directory for uploads and matplotlib config for Vercel deployment
UPLOAD_FOLDER = os.path.join(tempfile.gettempdir(), 'uploads')
os.environ['MPLCONFIGDIR'] = os.path.join(tempfile.gettempdir(), 'matplotlib')

ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

FEATURES = [
    'Inflight wifi service',
    'Ease of Online booking',
    'Food and drink',
    'Online boarding',
    'Seat comfort',
    'Inflight entertainment',
    'On-board service',
    'Leg room service',
    'Baggage handling',
    'Checkin service',
    'Inflight service',
    'Cleanliness',
    'Flight Distance',
    'Age'
]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100, facecolor='white')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath, index_col=0)
    df = df.dropna()
    df = df.drop_duplicates()
    available = [f for f in FEATURES if f in df.columns]
    X = df[available].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X, X_scaled, available

def plot_elbow(X_scaled):
    inertia = []
    k_range = range(1, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=3)
        km.fit(X_scaled)
        inertia.append(km.inertia_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(k_range), inertia, marker='o', color='#4361ee', linewidth=2, markersize=8)
    ax.set_xlabel('Jumlah Cluster (K)', fontsize=12)
    ax.set_ylabel('Inertia (WCSS)', fontsize=12)
    ax.set_title('Metode Elbow untuk Menentukan K Optimal', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig_to_base64(fig)

def plot_silhouette(X_scaled):
    scores = []
    k_range = range(2, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=3)
        labels = km.fit_predict(X_scaled)
        sample_sz = 3000 if len(X_scaled) > 3000 else None
        scores.append(silhouette_score(X_scaled, labels, sample_size=sample_sz, random_state=42))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(k_range), scores, marker='o', color='#f72585', linewidth=2, markersize=8)
    ax.set_xlabel('Jumlah Cluster (K)', fontsize=12)
    ax.set_ylabel('Silhouette Score', fontsize=12)
    ax.set_title('Metode Silhouette Score untuk Menentukan K Optimal', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    best_k = list(k_range)[np.argmax(scores)]
    return fig_to_base64(fig), best_k, round(max(scores), 4)

def plot_scatter(df, feature_x, feature_y):
    palette = ['#4361ee', '#f72585', '#4cc9f0', '#7209b7', '#4ade80']
    n_clusters = df['Cluster'].nunique()
    colors = palette[:n_clusters]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cluster in enumerate(sorted(df['Cluster'].unique())):
        subset = df[df['Cluster'] == cluster]
        ax.scatter(subset[feature_x], subset[feature_y],
                   label=f'Cluster {cluster}', alpha=0.6, color=colors[i % len(colors)], s=30)
    ax.set_xlabel(feature_x, fontsize=11)
    ax.set_ylabel(feature_y, fontsize=11)
    ax.set_title(f'Hasil Clustering: {feature_x} vs {feature_y}', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig_to_base64(fig)

def plot_cluster_distribution(df):
    counts = df['Cluster'].value_counts().sort_index()
    palette = ['#4361ee', '#f72585', '#4cc9f0', '#7209b7', '#4ade80']
    colors = palette[:len(counts)]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([f'Cluster {i}' for i in counts.index], counts.values, color=colors)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(val), ha='center', fontsize=10, fontweight='bold')
    ax.set_ylabel('Jumlah Data', fontsize=11)
    ax.set_title('Distribusi Penumpang per Cluster', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    return fig_to_base64(fig)

def plot_radar(df, features):
    cluster_means = df.groupby('Cluster')[features].mean()
    n_clusters = len(cluster_means)
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]
    palette = ['#4361ee', '#f72585', '#4cc9f0', '#7209b7', '#4ade80']
    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw=dict(polar=True))
    for i, (idx, row) in enumerate(cluster_means.iterrows()):
        values = row.tolist() + [row.tolist()[0]]
        ax.plot(angles, values, label=f'Cluster {idx}', color=palette[i % len(palette)], linewidth=2)
        ax.fill(angles, values, alpha=0.1, color=palette[i % len(palette)])
    ax.set_xticks(angles[:-1])
    short_labels = [f[:12] for f in features]
    ax.set_xticklabels(short_labels, size=8)
    ax.set_title('Profil Rata-rata per Cluster (Radar Chart)', fontsize=12, fontweight='bold', pad=15)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    return fig_to_base64(fig)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    use_default = request.form.get('use_default')
    if use_default:
        filepath = 'airline_passengers.csv'
        if not os.path.exists(filepath):
            flash('Dataset default tidak ditemukan.', 'danger')
            return redirect(url_for('index'))
    else:
        if 'file' not in request.files:
            flash('Tidak ada file yang dipilih.', 'danger')
            return redirect(url_for('index'))
        file = request.files['file']
        if file.filename == '' or not allowed_file(file.filename):
            flash('File tidak valid. Harap upload file CSV.', 'danger')
            return redirect(url_for('index'))
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

    try:
        df, X, X_scaled, available_features = load_and_preprocess(filepath)
        session['filepath'] = filepath
        session['available_features'] = available_features

        n_rows, n_cols = df.shape
        preview = df.head(10).to_html(classes='table table-sm table-striped table-hover', index=False)
        stats = df[available_features].describe().round(2).to_html(classes='table table-sm table-bordered', index=True)

        elbow_img = plot_elbow(X_scaled)
        silhouette_img, best_k, best_score = plot_silhouette(X_scaled)

        return render_template('preview.html',
                               preview=preview,
                               stats=stats,
                               n_rows=n_rows,
                               n_cols=n_cols,
                               features=available_features,
                               elbow_img=elbow_img,
                               silhouette_img=silhouette_img,
                               best_k=best_k,
                               best_score=best_score)
    except Exception as e:
        flash(f'Error memproses file: {str(e)}', 'danger')
        return redirect(url_for('index'))

@app.route('/cluster', methods=['POST'])
def cluster():
    try:
        k = int(request.form.get('k', 3))
        filepath = session.get('filepath', 'airline_passengers.csv')
        available_features = session.get('available_features', FEATURES)

        df, X, X_scaled, _ = load_and_preprocess(filepath)

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=5)
        df['Cluster'] = kmeans.fit_predict(X_scaled)

        sample_sz = 3000 if len(X_scaled) > 3000 else None
        sil_score = silhouette_score(X_scaled, df['Cluster'], sample_size=sample_sz, random_state=42)
        inertia = kmeans.inertia_

        # Cluster interpretation
        service_features = [f for f in available_features if f in [
            'Inflight wifi service', 'Food and drink', 'Seat comfort',
            'Inflight entertainment', 'On-board service', 'Inflight service'
        ]]
        cluster_means = df.groupby('Cluster')[available_features].mean().round(2)
        cluster_counts = df['Cluster'].value_counts().sort_index()

        # Cluster labels based on average service scores
        avg_service = df.groupby('Cluster')[service_features].mean().mean(axis=1) if service_features else cluster_means.mean(axis=1)
        rank = avg_service.rank()
        cluster_labels = {}
        label_map = {1: '🔴 Layanan Rendah', 2: '🟡 Layanan Menengah', 3: '🟢 Layanan Tinggi'}
        if k == 3:
            for idx in rank.index:
                cluster_labels[idx] = label_map.get(int(rank[idx]), f'Cluster {idx}')
        else:
            for idx in rank.index:
                cluster_labels[idx] = f'Cluster {idx}'

        # Scatter plot (2 features)
        fx = available_features[0] if len(available_features) > 0 else 'Seat comfort'
        fy = available_features[3] if len(available_features) > 3 else 'Inflight entertainment'
        scatter_img = plot_scatter(df, fx, fy)
        dist_img = plot_cluster_distribution(df)

        radar_features = available_features[:8] if len(available_features) >= 8 else available_features
        radar_img = plot_radar(df, radar_features)

        cluster_means_html = cluster_means.to_html(classes='table table-sm table-bordered table-hover', index=True)

        result_preview = df[['Cluster'] + available_features[:5]].head(20).to_html(
            classes='table table-sm table-striped table-hover', index=False)

        return render_template('result.html',
                               k=k,
                               sil_score=round(sil_score, 4),
                               inertia=round(inertia, 2),
                               scatter_img=scatter_img,
                               dist_img=dist_img,
                               radar_img=radar_img,
                               cluster_means_html=cluster_means_html,
                               cluster_counts=cluster_counts.to_dict(),
                               cluster_labels=cluster_labels,
                               result_preview=result_preview,
                               total_data=len(df),
                               feature_x=fx,
                               feature_y=fy)
    except Exception as e:
        flash(f'Error saat clustering: {str(e)}', 'danger')
        return redirect(url_for('index'))

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True)
