# Detección de toxicidad en chats de videojuegos con DistilBERT

Proyecto Final de **Procesamiento de Lenguaje Natural** · Facultad de Matemáticas, Universidad Autónoma de Yucatán
Profesor: Dr. Jorge Carlos Reyes Magaña

**Equipo:** Carlos Ermilo Manzanero Canto · David Ernesto Escalante García · Iván Augusto Pérez Saldívar · Bryan Chale Chan

Analizamos, ejecutamos y evaluamos el modelo [`yehort/distilbert-gaming-chat-toxicity-en`](https://huggingface.co/yehort/distilbert-gaming-chat-toxicity-en), un DistilBERT ajustado para clasificar mensajes de chat de Dota 2 como **tóxicos** o **no tóxicos** (Tereshchenko y Hämäläinen, 2025).

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `Proyecto_Final_PLN_toxicidad_videojuegos.ipynb` | Notebook principal: uso con `pipeline`, flujo paso a paso con `AutoTokenizer` y `AutoModelForSequenceClassification`, ejemplos propios, evaluación en CONDA, análisis de errores, comparación con el registro de entrenamiento del modelo, prueba en otro juego (League of Legends) y ajuste fino adicional con CONDA |
| `requirements.txt` | Versiones de las bibliotecas de la ejecución de referencia |
| `resultados/` | Salidas de la ejecución de referencia (Google Colab, GPU T4): métricas, predicciones, gráficas y versiones exactas. Se vuelven a generar al ejecutar el notebook |

## Resultados principales

Evaluación en la partición de validación de CONDA (8,706 mensajes, 20 % tóxicos), umbral 0.5:

| Métrica | Ficha del modelo | CONDA (nuestra evaluación) | IC 95 % (CONDA) |
|---|---|---|---|
| Accuracy | 0.943 | 0.878 | 0.870 – 0.884 |
| Precision | 0.954 | 0.749 | 0.726 – 0.772 |
| Recall | 0.918 | 0.593 | 0.570 – 0.614 |
| F1 | 0.936 | 0.662 | 0.643 – 0.680 |

- Detecta el 86 % de la toxicidad explícita (clase E), pero solo el 6 % de la implícita (clase I).
- Marca como tóxicos el 5 % de los mensajes no tóxicos (clases A y O), casi siempre por groserías no dirigidas a nadie.
- Las métricas de la ficha coinciden con la validación del checkpoint que se eligió durante el entrenamiento (≈654 mensajes, ≈45 % tóxicos); ver la sección 4.4 del notebook.
- En otro juego (League of Legends, 1,500 partidas, etiqueta débil) marcó el 12.2 % de los mensajes del jugador reportado contra el 8.4 % de los demás. Comparando proporciones dentro de cada partida, el AUC es 0.65 (0.5 = azar): hay señal, pero débil. El reportado escribe 1.7 veces más que los demás, así que contar mensajes marcados exagera la separación; ver la sección 4.5.
- Con un ajuste fino adicional en el train de CONDA (2 minutos en una T4), el F1 en la validación sube de 0.662 a 0.864 (IC 95 % de la diferencia: +0.19 a +0.22) y, sin mensajes repetidos de train, de 0.706 a 0.845. La toxicidad implícita detectada pasa de 6 % a 72 %. En League of Legends casi no cambia (AUC de 0.65 a 0.67); ver la sección 4.7.

## Cómo ejecutarlo

### Opción A: Google Colab (recomendada)

1. Abrir el notebook en Colab (*Archivo → Abrir notebook → GitHub* y pegar la URL de este repositorio, o subir el `.ipynb`).
2. *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*.
3. *Entorno de ejecución → Ejecutar todas*.

La primera celda instala `transformers==5.24.1` y `datasets==5.2.0`. Al terminar, Colab descarga `resultados.zip` con todas las salidas. No se necesita cuenta de Hugging Face. La sección 4.5 (League of Legends) necesita el archivo `chatlogs.csv`: se puede descargar a mano y subir a Colab (ver *Datos*) o bajar solo con credenciales de Kaggle (`KAGGLE_USERNAME` y `KAGGLE_KEY` en los *Secrets* de Colab), que también usa la sección opcional 4.6 (GOSU.ai). Sin archivo ni credenciales, esas secciones se omiten y el notebook sigue. La sección 4.7 (ajuste fino) necesita GPU; en CPU se omite.

### Opción B: local

Con Python 3.13:

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook Proyecto_Final_PLN_toxicidad_videojuegos.ipynb
```

Después: *Kernel → Restart & Run All*.

## Reproducibilidad

| Elemento | Valor |
|---|---|
| Semilla | `42` (Python, NumPy, PyTorch y `transformers.set_seed`); también se usa en los muestreos y en el *bootstrap* |
| Umbral de decisión | `0.5` sobre P(tóxico) |
| Longitud máxima | `128` tokens (la misma que usa el ejemplo de la ficha) |
| Versión del modelo | Commit `c62b2acc0225e6a5e302c5f8e92904929f8677af` en la ejecución de referencia; el notebook lo registra en `resultados/metricas.json`. Para congelarlo, copiar ese hash en `MODELO_REVISION` |
| Hardware | Se registra automáticamente en `resultados/metricas.json`. Ejecución de referencia: Google Colab, GPU NVIDIA Tesla T4 (15.6 GB), 2 núcleos de CPU, 13.6 GB de RAM. En CPU también funciona, solo más lento |
| Versiones | `requirements.txt` (copiado de la ejecución de referencia) y, para cada ejecución, `resultados/versiones.txt` |
| Repetibilidad | Dos ejecuciones completas en Colab (GPU T4) dieron exactamente las mismas métricas, predicciones y matriz de confusión; solo cambió la velocidad |

## Datos

**Evaluación principal: CONDA** (Weld et al., 2021). Mensajes de 1,921 partidas de Dota 2 anotados por jugadores en cuatro intenciones: E (toxicidad explícita), I (toxicidad implícita), A (acción) y O (otro).

- Se descarga sola desde Hugging Face: [`Matrix430/CONDA`](https://huggingface.co/datasets/Matrix430/CONDA), archivo `valid.csv` (partición oficial de validación, 8,706 filas).
- Respaldo automático si ese repositorio falla: [`elasticmc/CONDA`](https://huggingface.co/datasets/elasticmc/CONDA), con una muestra aleatoria del mismo tamaño y semilla 42.
- Limpieza: se descartan filas sin texto o sin clase, con clase distinta de E/I/A/O o vacías al quitar el marcador `[SEPA]` (que une mensajes seguidos del mismo jugador). En la ejecución de referencia no se descartó ninguna fila: se evaluaron los **8,706 mensajes**. El notebook imprime cuántas filas elimina cada filtro.
- Conversión a binario: E e I → tóxico; A y O → no tóxico.

**Prueba en otro juego: League of Legends Tribunal Chatlogs** (Kaggle, [`simshengxue/league-of-legends-tribunal-chatlogs`](https://www.kaggle.com/datasets/simshengxue/league-of-legends-tribunal-chatlogs), licencia desconocida). Más de un millón de mensajes de unos 10,000 casos del Tribunal de League of Legends, anteriores a 2015. No tiene etiqueta por mensaje: indica si cada mensaje lo escribió el jugador reportado, un aliado o un enemigo, y el motivo de reporte más común. Lo usamos como etiqueta débil sobre una muestra de 1,500 partidas (semilla 42): medimos si el modelo marca más mensajes del reportado que de los demás. No da precision ni recall.

  Para usarlo sin credenciales: en la pestaña *Data* de la página del dataset, descargar `chatlogs.csv` (≈122 MB; Kaggle pide iniciar sesión) o el `.zip` del botón *Download*, y subirlo al panel *Archivos* de Colab o a la raíz de Google Drive (montado). El notebook lo encuentra solo; si está en otro lugar, poner su ruta en `RUTA_LOL`.

**Ajuste fino adicional: partición de entrenamiento de CONDA** (`Matrix430/CONDA`, archivo `train.csv`, 26,086 mensajes; se descarga sola). La sección 4.7 continúa el entrenamiento del modelo con estos datos (3 épocas, lote 32, learning rate 2e-5, AdamW) y elige la época con un 10 % de las partidas de train apartado como desarrollo. La partición oficial de CONDA está hecha mensaje por mensaje: 1,754 de las 1,760 partidas de la validación también aparecen en train y el 34 % de sus mensajes están repetidos tal cual. Por eso el notebook también reporta el resultado en la validación sin mensajes repetidos.

**Opcional: GOSU AI English Dota 2 Game Chats** (Kaggle, [`danielfesalbon/gosu-ai-english-dota-chat`](https://www.kaggle.com/datasets/danielfesalbon/gosu-ai-english-dota-chat)), el conjunto con el que se entrenó el modelo. Es un archivo de ≈147 KB con licencia desconocida según Kaggle. Según el artículo, el ajuste fino usó 2,613 mensajes de entrenamiento y 654 de prueba (≈45 % tóxicos). Requiere credenciales de Kaggle y está desactivado por defecto (`USAR_GOSU = False`). Como no se publicó qué mensajes se usaron para prueba, sus resultados pueden estar inflados.

## Archivos de resultados

| Archivo | Contenido |
|---|---|
| `metricas.json` | Todas las métricas, intervalos de confianza, hardware, versiones y *commit* del modelo |
| `comparacion_ficha_vs_conda.csv` | Métricas de la ficha vs. las obtenidas en CONDA |
| `desempeno_por_clase.csv` | Porcentaje marcado como tóxico por clase E, I, A y O |
| `barrido_umbral.csv` | Precision, recall y F1 para umbrales de 0.05 a 0.95 |
| `predicciones_conda.csv` | Probabilidad y predicción para cada mensaje |
| `ejemplos_propios.csv` | Resultados con los mensajes escritos por el equipo |
| `errores_ejemplo.csv` | Falsos positivos y falsos negativos con mayor confianza |
| `tokenizacion.txt` | Ejemplo de tokenización WordPiece; compara inglés estándar, jerga de videojuegos y español |
| `lol_por_grupo.csv`, `lol_por_motivo.csv`, `lol_partidas.csv` | Prueba en League of Legends: mensajes marcados por grupo y por motivo de reporte, y resultado por partida (sección 4.5) |
| `lol_jugadores.csv` | Mensajes y mensajes marcados de cada jugador por partida. Lo genera la sección 4.5 (control por volumen) |
| `ajuste_fino_metricas.csv`, `ajuste_fino_por_clase.csv`, `ajuste_fino_ejemplos.csv`, `ajuste_fino_entrenamiento.csv` | Ajuste fino con CONDA: métricas del original y del ajustado (validación completa y sin repetidos), porcentaje marcado por clase, ejemplos propios y pérdida/F1 por época. Los genera la sección 4.7 |
| `entrenamiento_ficha.json` | Datos del registro de entrenamiento del modelo (`trainer_state.json`). Lo genera la sección 4.4 |
| `versiones.txt` | Versiones exactas de los paquetes de esa ejecución |
| `fig1` a `fig6` (`.png`) | Gráficas para el reporte y la presentación (`fig5_lol.png` sale de la sección 4.5 y `fig6_ajuste_fino.png` de la 4.7) |

## Referencias

- Blackburn, J., & Kwak, H. (2014). STFU NOOB! Predicting crowdsourced decisions on toxic behavior in online games. En *Proceedings of the 23rd International Conference on World Wide Web* (pp. 877–888). https://doi.org/10.1145/2566486.2567987
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. En *Proceedings of NAACL-HLT 2019* (pp. 4171–4186). https://doi.org/10.18653/v1/N19-1423
- Fesalbon, D. (2023). *GOSU AI English Dota 2 Game Chats* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/danielfesalbon/gosu-ai-english-dota-chat
- Matrix430. (s. f.). *CONDA* [Conjunto de datos; copia de la partición oficial]. Hugging Face. https://huggingface.co/datasets/Matrix430/CONDA
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. *arXiv*. https://arxiv.org/abs/1910.01108
- simshengxue. (2020). *League of Legends Tribunal Chatlogs* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/simshengxue/league-of-legends-tribunal-chatlogs
- Tereshchenko, Y. (2025). *distilbert-gaming-chat-toxicity-en* [Modelo, commit c62b2ac]. Hugging Face. https://huggingface.co/yehort/distilbert-gaming-chat-toxicity-en
- Tereshchenko, Y., & Hämäläinen, M. (2025). Efficient toxicity detection in gaming chats: A comparative study of embeddings, fine-tuned transformers and LLMs. *Journal of Data Mining & Digital Humanities*, NLP4DH. https://doi.org/10.46298/jdmdh.16280
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. En *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1706.03762
- Weld, H., Huang, G., Lee, J., Zhang, T., Wang, K., Guo, X., Long, S., Poon, J., & Han, S. C. (2021). CONDA: A CONtextual Dual-Annotated dataset for in-game toxicity understanding and detection. En *Findings of ACL-IJCNLP 2021*. https://doi.org/10.18653/v1/2021.findings-acl.213
- Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., ... Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. En *Proceedings of EMNLP 2020: System Demonstrations* (pp. 38–45). https://doi.org/10.18653/v1/2020.emnlp-demos.6

## Licencias y uso de IA

- El modelo se distribuye bajo licencia MIT: el apéndice A del artículo dice que todo el código, los modelos y los archivos asociados se publican con esa licencia. La ficha en Hugging Face no declara licencia en sus metadatos.
- Para preparar el código y la documentación se usaron herramientas de IA generativa como apoyo, como permiten los lineamientos del proyecto.
