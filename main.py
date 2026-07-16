import numpy as np
import random
import matplotlib.pyplot as plt

# Parámetros del algoritmo de Evolución Diferencial
TAM_POBLACION = 64
NUM_GENERACION = 50
F = 0.7  # Factor de mutación
CR = 0.8 # Probabilidad de cruza

def michalewicz(individuo):
    x = individuo[0]
    y = individuo[1]
    
    # Se aplica la sumatoria para i=1 (correspondiente a x) e i=2 (correspondiente a y)
    # Nota: np.sin espera radianes. El índice "i" se usa como 1 y 2 respectivamente.
    termino1 = np.sin(x) * (np.sin((1 * x**2) / np.pi))**20
    termino2 = np.sin(y) * (np.sin((2 * y**2) / np.pi))**20
    
    resultado = -(termino1 + termino2)
    return resultado

def six_hump_camel(individuo):
    x1 = individuo[0]
    x2 = individuo[1]
    
    # Fórmula de Six-Hump Camel Function
    termino1 = (4 - 2.1 * x1**2 + (x1**4) / 3) * x1**2
    termino2 = x1 * x2
    termino3 = (4 * x2**2 - 4) * x2**2
    
    resultado = termino1 + termino2 + termino3
    return resultado

def generar_poblacion(lim_min, lim_max, dimension):
    poblacion = []
    for i in range(TAM_POBLACION):
        nuevo_individuo = np.random.uniform(lim_min, lim_max, dimension)
        poblacion.append(nuevo_individuo)
    return poblacion

def EvolucionDiferencial(funcion_objetivo, lim_min, lim_max, dimension, nombre_funcion):
    poblacion_media = []
    historial_fitness = []

    # 1. Inicialización
    poblacion = generar_poblacion(lim_min, lim_max, dimension)
    poblacion_inicial = poblacion.copy()

    for generacion in range(NUM_GENERACION):
        if generacion == NUM_GENERACION // 2:
            poblacion_media = poblacion.copy()
            
        nueva_poblacion = []

        for i in range(TAM_POBLACION):
            objetivo = poblacion[i]

            # Seleccionamos 3 individuos aleatorios distintos al actual (i)
            indices_validos = list(range(TAM_POBLACION))
            indices_validos.remove(i)
            a, b, c = random.sample(indices_validos, 3)
            
            # 2. Mutación
            # vector mutante = vector_a + F * (vector_b - vector_c)
            mutante = poblacion[a] + F * (poblacion[b] - poblacion[c])

            # 3. Cruza (Recombinación Binomial)
            prueba = np.copy(objetivo)

            j_rand = random.randint(0, dimension - 1) 
            
            for j in range(dimension):
                if random.random() < CR or j == j_rand:
                    prueba[j] = mutante[j]

            prueba = np.clip(prueba, lim_min, lim_max)

            # 4. Selección
            if funcion_objetivo(prueba) <= funcion_objetivo(objetivo):
                nueva_poblacion.append(prueba)
            else:
                nueva_poblacion.append(objetivo)

        poblacion = nueva_poblacion
        
        # Guardar el mejor valor de la generación actual para la gráfica
        mejor_individuo = min(poblacion, key=funcion_objetivo)
        historial_fitness.append(funcion_objetivo(mejor_individuo))

    mejor_global = min(poblacion, key=funcion_objetivo)
    
    print(f"\n------RESULTADOS DE LA OPTIMIZACIÓN: {nombre_funcion}------\n")
    print(f"Mejor valor encontrado f(x): {funcion_objetivo(mejor_global):.6f}")
    print(f"Coordenadas óptimas:  \n\t X1 = {mejor_global[0]:.4f}, \n\t X2 = {mejor_global[1]:.4f}\n")

    graficar_fitness(historial_fitness, nombre_funcion)
    graficar_2D(poblacion_inicial, f'Población Inicial - {nombre_funcion}', funcion_objetivo, lim_min, lim_max)
    graficar_2D(poblacion_media, f'Población Intermedia - {nombre_funcion}', funcion_objetivo, lim_min, lim_max)
    graficar_2D(poblacion, f'Población Final - {nombre_funcion}', funcion_objetivo, lim_min, lim_max)

def graficar_fitness(historial_fitness, titulo):
    plt.figure(figsize=(8, 4))
    
    plt.plot(historial_fitness, color='purple', linewidth=2.5)
    plt.title(f'Evolución del Mejor Fitness - {titulo}', fontsize=12)
    plt.xlabel('Generación')
    plt.ylabel('Valor de la Función')
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def graficar_2D(poblacion, titulo, funcion_fondo, lim_min, lim_max):
    lista_x = []
    lista_y = []

    for ind in poblacion:
        lista_x.append(ind[0])
        lista_y.append(ind[1])

    X, Y = np.meshgrid(np.linspace(lim_min[0], lim_max[0], 200), 
                       np.linspace(lim_min[1], lim_max[1], 200))
    
    Z = funcion_fondo([X, Y])

    plt.figure(figsize=(7, 6))
    
    contorno = plt.contourf(X, Y, Z, levels=50, cmap='viridis', alpha=0.9)
    plt.colorbar(contorno, label='Valor f(x, y)')
    
    plt.scatter(lista_x, lista_y, color='cyan', edgecolors='black', s=25, linewidth=0.5, label='Individuos')
    
    plt.xlabel('X (dimensión 1)')
    plt.ylabel('Y (dimensión 2)')
    plt.title(titulo)
    plt.legend()
    plt.show()

def main():
    print("\033[H\033[J", end="") # borra la pantalla

    # --- Función Michalewicz ---
    # Límites: [0, pi] para ambas dimensiones
    limites_min_m = np.array([0, 0])
    limites_max_m = np.array([np.pi, np.pi])
    print('Optimizando función Michalewicz (1) con Evolución Diferencial...')
    EvolucionDiferencial(michalewicz, limites_min_m, limites_max_m, 2, 'Michalewicz')

    # --- Six-Hump Camel Function ---
    # Límites asimétricos: X1 en [-3, 3] y X2 en [-2, 2]
    limites_min_c = np.array([-3, -2])
    limites_max_c = np.array([3, 2])
    print('Optimizando función Six-Hump Camel (2) con Evolución Diferencial...')
    EvolucionDiferencial(six_hump_camel, limites_min_c, limites_max_c, 2, 'Six-Hump Camel')

if __name__ == "__main__":
    main()