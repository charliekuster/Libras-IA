# Tradutor de Libras em tempo real

Projeto em Python com OpenCV e MediaPipe Hands para reconhecer sinais estaticos do alfabeto a partir dos landmarks da mao.

## Estrutura esperada da base

A base deve seguir o formato:

```text
archive/
  train/
    A/
    B/
    C/
  test/
    A/
    B/
    C/
```

Cada pasta de letra pode ter imagens `.jpg`, `.jpeg`, `.png`, `.bmp` ou `.webp`.

## Treinar o modelo

Use o ambiente `venv` que ja existe nesta pasta:

```bash
source venv/bin/activate
python baixar_modelo_mediapipe.py
python treinar_modelo.py
```

Para um treino mais rapido durante testes:

```bash
python treinar_modelo.py --max-por-classe 300
```

O treinamento gera:

```text
modelo/libras_knn.xml
modelo/labels.json
```

## Rodar a webcam

```bash
source venv/bin/activate
python tradutor_libras_tempo_real.py
```

Controles:

- `q` ou `Esc`: sair.
- `c`: limpar a frase.

## Logica da frase

- 1 mao detectada: o modelo preve a letra e adiciona essa letra ao historico.
- 0 maos detectadas: adiciona um espaco apenas se a frase ainda nao terminar com espaco.
- 2 maos detectadas: funciona como Backspace e apaga o ultimo caractere.
- Todas as acoes respeitam o cooldown configurado com `--cooldown`, por padrao `2.0` segundos.

Exemplo:

```bash
python tradutor_libras_tempo_real.py --cooldown 1.5
```

## Observacao sobre letras

A base atual possui as letras:

```text
A B C D E F G I L M N O P Q R S T U V W Y
```

Letras sem imagens na base nao podem ser aprendidas pelo modelo ate que novas amostras sejam adicionadas.
