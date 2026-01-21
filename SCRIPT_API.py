from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

app = FastAPI(title="API Salud - KMeans")

# Variable global para almacenar el DataFrame
df_global = None

# Endpoint raíz - Interfaz web
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>API Salud - K-Means Clustering</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 10px;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
                padding: 30px;
                overflow-x: hidden;
            }
            h1 {
                color: #333;
                margin-bottom: 30px;
                text-align: center;
            }
            .section {
                margin-bottom: 30px;
            }
            .section:has(#grafico) {
                display: flex;
                flex-direction: column;
                align-items: center;
                width: 100%;
            }
            .section h2 {
                color: #667eea;
                font-size: 18px;
                margin-bottom: 15px;
                border-bottom: 2px solid #667eea;
                padding-bottom: 10px;
            }
            .input-group {
                display: flex;
                gap: 10px;
                margin-bottom: 15px;
                flex-wrap: wrap;
            }
            input[type="file"],
            input[type="number"],
            button {
                padding: 10px 15px;
                border: 1px solid #ddd;
                border-radius: 5px;
                font-size: 14px;
            }
            button {
                background: #667eea;
                color: white;
                border: none;
                cursor: pointer;
                font-weight: bold;
                transition: background 0.3s;
            }
            button:hover {
                background: #764ba2;
            }
            input[type="number"] {
                width: 100px;
            }
            #resultado {
                background: #f8f9fa;
                padding: 15px;
                border-radius: 5px;
                margin-top: 10px;
                display: none;
            }
            #grafico {
                margin-top: 20px;
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 0;
                width: 100%;
                max-width: 1100px;
                height: 550px;
                overflow: hidden;
            }
            .row {
                display: grid;
                grid-template-columns: 1fr;
                gap: 30px;
                margin-top: 20px;
            }
            .graph-section {
                display: flex;
                flex-direction: column;
            }
            @media (max-width: 768px) {
                .row {
                    grid-template-columns: 1fr;
                }
            }
            .error {
                color: #d32f2f;
                padding: 10px;
                background: #ffebee;
                border-radius: 5px;
                margin-top: 10px;
                display: none;
            }
            .success {
                color: #388e3c;
                padding: 10px;
                background: #e8f5e9;
                border-radius: 5px;
                margin-top: 10px;
                display: none;
            }
            .cluster-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            }
            .cluster-card h3 {
                margin-bottom: 10px;
                font-size: 16px;
            }
            .cluster-card .stat {
                display: flex;
                justify-content: space-between;
                margin: 8px 0;
                font-size: 14px;
            }
            #analisisSection h3 {
                color: #667eea;
                margin-bottom: 10px;
            }
            #varianzaList {
                display: flex;
                gap: 10px;
                flex-wrap: wrap;
            }
            .varianza-item {
                background: white;
                padding: 10px 15px;
                border-radius: 5px;
                border-left: 4px solid #667eea;
                font-weight: bold;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                background: white;
                border-radius: 5px;
                overflow: hidden;
                box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            }
            table thead {
                background: #667eea;
                color: white;
            }
            table th {
                padding: 12px;
                text-align: left;
                font-weight: bold;
            }
            table td {
                padding: 10px 12px;
                border-bottom: 1px solid #e0e0e0;
            }
            table tbody tr:hover {
                background: #f8f9fa;
            }
            #dataPreview {
                margin-top: 20px;
                overflow-x: auto;
                width: 100%;
            }
            #dataPreview table {
                min-width: 100%;
                table-layout: auto;
            }
            #dataPreview th {
                white-space: nowrap;
                padding: 10px 8px !important;
                font-size: 12px;
            }
            #dataPreview td {
                padding: 8px !important;
                font-size: 12px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 API Salud - K-Means Clustering</h1>
            
            <div class="row">
                <!-- Sección de carga -->
                <div>
                    <div class="section">
                        <h2>1. Cargar Datos</h2>
                        <div class="input-group">
                            <input type="file" id="csvFile" accept=".csv">
                            <button onclick="cargarCSV()">Cargar CSV</button>
                        </div>
                        <div class="success" id="successMsg"></div>
                        <div class="error" id="errorMsg"></div>
                        <div id="dataPreview"></div>
                    </div>
                </div>

                <!-- Sección de configuración -->
                <div>
                    <div class="section">
                        <h2>2. Configurar K-Means</h2>
                        <label for="numClusters" style="display: block; margin-bottom: 10px;">Número de Clusters:</label>
                        <div class="input-group">
                            <input type="number" id="numClusters" value="3" min="2" max="10">
                            <button onclick="visualizarKMeans()">Visualizar</button>
                        </div>
                    </div>
                </div>

                <!-- Gráfico -->
                <div>
                    <div class="section">
                        <h2>3. Resultado K-Means (PCA 3D)</h2>
                        <div id="grafico"></div>
                    </div>
                </div>
            </div>

            <!-- Sección de análisis -->
            <div class="section" id="analisisSection" style="display: none; margin-top: 30px;">
                <h2>📈 Análisis de Clusters</h2>
                <div id="analisisContent" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-top: 15px;">
                </div>
                <div id="varianzaContent" style="margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 5px;">
                    <h3>Varianza Explicada por Componentes</h3>
                    <div id="varianzaList"></div>
                </div>
            </div>
        </div>

        <script>
            async function cargarCSV() {
                const fileInput = document.getElementById('csvFile');
                const file = fileInput.files[0];
                
                if (!file) {
                    mostrarError('Por favor selecciona un archivo CSV');
                    return;
                }

                const formData = new FormData();
                formData.append('file', file);

                try {
                    const response = await fetch('/upload_csv/', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        mostrarExito(`✓ Archivo cargado: ${data.filas} filas, ${data.columnas} columnas`);
                        limpiarError();
                        
                        // Cargar preview de datos
                        const previewResponse = await fetch('/data_preview/');
                        const previewData = await previewResponse.json();
                        
                        if (previewData.error) {
                            mostrarError(previewData.error);
                        } else {
                            mostrarPreviewDatos(previewData);
                        }
                    } else {
                        mostrarError('Error al cargar el archivo');
                    }
                } catch (error) {
                    mostrarError('Error: ' + error.message);
                }
            }

            function mostrarPreviewDatos(data) {
                const previewDiv = document.getElementById('dataPreview');
                
                // Limitar a 10 columnas
                const columnas = data.columns.slice(0, 10);
                
                // Crear tabla
                let html = '<h3 style="color: #667eea; margin-top: 20px;">📋 Primeras 5 filas (10 primeras columnas)</h3>';
                html += '<table><thead><tr>';
                
                // Headers
                columnas.forEach(col => {
                    html += '<th>' + col + '</th>';
                });
                html += '</tr></thead><tbody>';
                
                // Rows
                data.rows.forEach(row => {
                    html += '<tr>';
                    row.slice(0, 10).forEach(cell => {
                        let value;
                        if (cell === null) {
                            value = 'N/A';
                        } else if (typeof cell === 'number') {
                            value = cell.toFixed(2);
                        } else {
                            value = cell;
                        }
                        html += '<td>' + value + '</td>';
                    });
                    html += '</tr>';
                });
                
                html += '</tbody></table>';
                previewDiv.innerHTML = html;
            }

            async function visualizarKMeans() {
                const k = document.getElementById('numClusters').value;
                
                if (!k || k < 2 || k > 10) {
                    mostrarError('El número de clusters debe estar entre 2 y 10');
                    return;
                }

                try {
                    const response = await fetch(`/pca_clusters/?k=${k}`);
                    const data = await response.json();

                    if (data.error) {
                        mostrarError(data.error);
                        return;
                    }

                    // Preparar datos para Plotly 3D
                    const clusters = {};
                    data.pca.forEach(punto => {
                        if (!clusters[punto.cluster]) {
                            clusters[punto.cluster] = { x: [], y: [], z: [] };
                        }
                        clusters[punto.cluster].x.push(punto.x);
                        clusters[punto.cluster].y.push(punto.y);
                        clusters[punto.cluster].z.push(punto.z);
                    });

                    // Crear trazas
                    const traces = [];
                    const colores = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B88B', '#ABEBC6'];
                    
                    Object.keys(clusters).forEach((cluster, index) => {
                        traces.push({
                            x: clusters[cluster].x,
                            y: clusters[cluster].y,
                            z: clusters[cluster].z,
                            mode: 'markers',
                            type: 'scatter3d',
                            name: `Cluster ${cluster}`,
                            marker: {
                                size: 5,
                                color: colores[index % colores.length],
                                opacity: 0.8,
                                line: { color: 'white', width: 0.5 }
                            }
                        });
                    });

                    // Layout 3D
                    const layout = {
                        title: `K-Means Clustering 3D (${k} clusters)`,
                        scene: {
                            xaxis: { title: 'PC1' },
                            yaxis: { title: 'PC2' },
                            zaxis: { title: 'PC3' },
                            camera: {
                                eye: { x: 1.5, y: 1.5, z: 1.3 }
                            }
                        },
                        hovermode: 'closest',
                        margin: { l: 0, r: 0, t: 50, b: 0 },
                        autosize: true,
                        height: 550
                    };

                    Plotly.newPlot('grafico', traces, layout, { responsive: true });
                    
                    // Mostrar análisis
                    mostrarAnalisis(data.stats, data.varianza_explicada);
                    limpiarError();
                } catch (error) {
                    mostrarError('Error: ' + error.message);
                }
            }

            function mostrarAnalisis(stats, varianza) {
                const analisisSection = document.getElementById('analisisSection');
                const analisisContent = document.getElementById('analisisContent');
                const varianzaList = document.getElementById('varianzaList');
                
                // Limpiar contenido anterior
                analisisContent.innerHTML = '';
                varianzaList.innerHTML = '';
                
                // Mostrar estadísticas por cluster
                Object.keys(stats).forEach(clusterId => {
                    const stat = stats[clusterId];
                    const card = document.createElement('div');
                    card.className = 'cluster-card';
                    card.innerHTML = `
                        <h3>Cluster ${clusterId}</h3>
                        <div class="stat">
                            <span>Tamaño:</span>
                            <strong>${stat.tamaño}</strong>
                        </div>
                        <div class="stat">
                            <span>Porcentaje:</span>
                            <strong>${stat.porcentaje}%</strong>
                        </div>
                    `;
                    analisisContent.appendChild(card);
                });
                
                // Mostrar varianza explicada
                varianza.forEach((v, index) => {
                    const item = document.createElement('div');
                    item.className = 'varianza-item';
                    item.textContent = `PC${index + 1}: ${(v * 100).toFixed(2)}%`;
                    varianzaList.appendChild(item);
                });
                
                analisisSection.style.display = 'block';
            }

            function mostrarError(mensaje) {
                const errorDiv = document.getElementById('errorMsg');
                errorDiv.textContent = mensaje;
                errorDiv.style.display = 'block';
                document.getElementById('successMsg').style.display = 'none';
            }

            function mostrarExito(mensaje) {
                const successDiv = document.getElementById('successMsg');
                successDiv.textContent = mensaje;
                successDiv.style.display = 'block';
            }

            function limpiarError() {
                document.getElementById('errorMsg').style.display = 'none';
            }
        </script>
    </body>
    </html>
    """

# Endpoint para subir CSV
@app.post("/upload_csv/")
async def upload_csv(file: UploadFile = File(...)):
    global df_global
    df_global = pd.read_csv(file.file)

    return {
        "mensaje": "Archivo cargado correctamente",
        "filas": df_global.shape[0],
        "columnas": df_global.shape[1],
        "nombres_columnas": list(df_global.columns)
    }

# Endpoint para obtener primeras 5 filas
@app.get("/data_preview/")
def data_preview():
    global df_global

    if df_global is None:
        return {"error": "Primero suba un archivo CSV"}

    df = df_global.head(5)
    
    return {
        "columns": list(df.columns),
        "rows": df.values.tolist(),
        "total_rows": len(df_global)
    }

# 🔵 NUEVO ENDPOINT K-MEANS
@app.post("/kmeans/{k}")
async def kmeans(file: UploadFile = File(...), k: int = 3):

    df = pd.read_csv(file.file)

    # Seleccionar solo variables numéricas
    df_numeric = df.select_dtypes(include=["int64", "float64"])

    # Escalado
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df_numeric)

    # K-Means
    model = KMeans(n_clusters=k, random_state=42)
    clusters = model.fit_predict(data_scaled)

    df["cluster"] = clusters

    return {
        "mensaje": "K-Means aplicado correctamente",
        "clusters_generados": k,
        "tamano_por_cluster": df["cluster"].value_counts().to_dict()
    }
@app.get("/pca_clusters/")
def pca_clusters(k: int = 3):
    global df_global

    if df_global is None:
        return {"error": "Primero suba un archivo CSV"}

    df = df_global.copy()

    # Seleccionar solo columnas numéricas
    df_num = df.select_dtypes(include=["int64", "float64"])

    # Escalar datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_num)

    # PCA a 3 componentes
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    # K-Means
    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    # Calcular estadísticas por cluster
    stats = {}
    for cluster_id in range(k):
        cluster_points = X_scaled[clusters == cluster_id]
        stats[cluster_id] = {
            "tamaño": int(len(cluster_points)),
            "porcentaje": round(100 * len(cluster_points) / len(X_scaled), 2)
        }

    return {
        "pca": [
            {"x": float(X_pca[i, 0]), "y": float(X_pca[i, 1]), "z": float(X_pca[i, 2]), "cluster": int(clusters[i])}
            for i in range(len(X_pca))
        ],
        "stats": stats,
        "varianza_explicada": [round(float(v), 2) for v in pca.explained_variance_ratio_]
    }

