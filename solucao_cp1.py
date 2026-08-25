import cv2
import numpy as np

# 1. Carregar imagem
img = cv2.imread("APPLIED_COMPUTER_VISION_CP1/img/cp1.png")
if img is None:
    raise FileNotFoundError("Imagem 'cp1.png' não encontrada.")

img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Kernel padrão para morfologia
kernel_pequeno = np.ones((5, 5), np.uint8)

# --- 2. Segmentação das Tampas Azuis ---
azul_min = np.array([90, 60, 50])
azul_max = np.array([130, 255, 255])
mascara_azul = cv2.inRange(img_hsv, azul_min, azul_max)

mascara_azul = cv2.morphologyEx(mascara_azul, cv2.MORPH_OPEN, kernel_pequeno)
mascara_azul = cv2.morphologyEx(mascara_azul, cv2.MORPH_CLOSE, kernel_pequeno)

# --- 3. Segmentação das Tampas Pretas ---
preto_min = np.array([0, 0, 0])
preto_max = np.array([180, 255, 65])
mascara_preto = cv2.inRange(img_hsv, preto_min, preto_max)

# Eliminar regiões azuis da máscara de pretos usando indexação NumPy
mascara_preto[mascara_azul > 0] = 0

# Morfologia para consolidar a estrutura das tampas
kernel_grande = np.ones((15, 15), np.uint8)
mascara_preto = cv2.morphologyEx(mascara_preto, cv2.MORPH_CLOSE, kernel_grande)
mascara_preto = cv2.morphologyEx(mascara_preto, cv2.MORPH_OPEN, kernel_pequeno)

# Salvar máscaras para o relatório
cv2.imwrite("evidencia_mascara_azul.png", mascara_azul)
cv2.imwrite("evidencia_mascara_preto.png", mascara_preto)

# --- 4. Filtragem por Área e Circularidade/Aspect Ratio ---
AREA_MINIMA = 5000  # Limiar elevado para eliminar manchas médias de sujeira

def processar_tampas(mascara, rotulo, cor_box, imagem_destino):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    contagem = 0
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        
        # Calcular razão de aspecto (proporção largura / altura)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        # Tampas são objetos redondos/quase quadrados (aspect ratio próximo de 1.0)
        # Filtra por área mínima e formato circular/quadrado
        if area >= AREA_MINIMA and (0.7 <= aspect_ratio <= 1.4):
            contagem += 1
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            
            # Desenhar Bounding Box
            cv2.rectangle(imagem_destino, (x, y), (x + w, y + h), cor_box, 3)
            
            # Rótulo acima da caixa
            texto_y = y - 10 if y - 10 > 15 else y + 20
            cv2.putText(
                imagem_destino,
                rotulo,
                (x, texto_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                cor_box,
                2
            )
            
    return contagem

imagem_final = img.copy()

# Processar tampas azuis (caixa em azul BGR)
total_azuis = processar_tampas(mascara_azul, "Tampa Azul", (255, 0, 0), imagem_final)

# Processar tampas pretas (caixa em verde BGR)
total_pretas = processar_tampas(mascara_preto, "Tampa Preta", (0, 255, 0), imagem_final)

total_geral = total_azuis + total_pretas

# --- 5. Saída no Console ---
print(f"Tampas azuis encontradas: {total_azuis}")
print(f"Tampas pretas encontradas: {total_pretas}")
print(f"Total de tampas: {total_geral}")

# --- 6. Salvar Imagem Resultante ---
cv2.imwrite("imagem_processada.png", imagem_final)
cv2.imshow("Resultado Final Perfeito", imagem_final)
cv2.waitKey(0)
cv2.destroyAllWindows()