# Trabajo practico 8 - Parte uno

## Ejercicio 3

> Explicar porqué dicha arquitectura es incapaz de aprender el XOR correctamente.

Hay tres razones por las cuales la red no logra aprender, y cada una de ellas contribuye a que le sea difícil aprender.

**1. La función de activación ReLU detiene el gradiente.** Los valores que devuelve ReLU son: z cuando z > 0, y 0 cuando z ≤ 0. Para calcular el gradiente de los pesos, se calcula la derivada de cada una de las operaciones y se aplica la regla de la cadena en cada una de ellas, donde también está incluida ReLU.

Cuando se saca la derivada de ReLU, si z ≤ 0, entonces el gradiente en ese punto es 0. El 0 viaja hacia atrás, hasta los pesos de la neurona, y esa entrada no aporta nada a su corrección. Dado que son cuatro entradas, si esto pasa para cada una de ellas, entonces el gradiente total de sus pesos es 0, sus pesos no cambian, y esto mismo sucede en las siguientes iteraciones.

**2. La neurona se muere.** Todo esto provoca que la neurona no cambie, es decir, que la neurona se "muera": a partir de ahí, sus pesos no se actualizan más.

Por ejemplo, con la semilla 3 (celda 4), una de las neuronas ocultas termina muerta: el error se estanca en 0.667 desde la época 100 y la red predice [0.33, 1.0, 0.33, 0.33] en vez de [0, 1, 1, 0].

**3. Una sola recta no alcanza.** Esto prácticamente desemboca en que la red intente aprender el XOR con una sola neurona, y para este punto hay que mencionar lo siguiente:

En el gráfico de la celda 6 se puede apreciar que los valores (1,0) y (0,1), que dan 1, están en una diagonal, y (0,0) y (1,1), que dan 0, en la otra. Entonces, tratar de separar los valores de salida 1 de los de salida 0 con una sola recta es imposible: se necesitan al menos 2 rectas.

La combinación de que una vez que la neurona muere sus pesos no cambian más, y del problema de separar los valores (1,0) y (0,1) con una sola recta, es lo que provoca que esta red entrenada con la función de activación ReLU no logre aprender.

Cabe mencionar que no es imposible que logre aprender, sino que es muy difícil. Para ver esto, veamos las semillas que se entrenaron (celda 5): se usaron 10 semillas, es decir, 10 redes entrenadas de forma independiente, para ver si lograron aprender o no. Vemos que de las 10 redes, solamente una logró aprender (la semilla 1), y que en 8 de las 9 que fallaron hay al menos una neurona muerta.
## Ejercicio 6
>  Explicar porqué dicha arquitectura (Tanh) es capaz de aprender el XOR correctamente.

Se debe principalmente a el Rango de las salidas esperadas. en el contexto de redes neuronales, es matematicamente mejor y mas eficiente modelar la funcion XOR en el rango de [-1,1], el cual tanh maneja de forma natural puesto que la funcion va desde -1 a 1
Tambien hay que tener en cuenta el problema de las neuronas muertas, al estar trabajando sobre el minimo teorico para la funcion XOR (2 neuronas), la red es extremadamente sensible a los valores iniciales de los pesos, en el caso de ReLU cualquier valor negativo termina en un gradiente cero, a difenrecia de Tanh.


## Integrantes:
- Sanchez Nicolai, Carlos Adrian
- Mastrangelo, Lautaro
- Panico, Nicolás
