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
  mov/
    oi.mov
    tudo bem.mov
    meu nome e.mov
```

Cada pasta de letra pode ter imagens `.jpg`, `.jpeg`, `.png`, `.bmp` ou `.webp`.
Os gestos dinamicos podem ser videos `.mov`, `.mp4`, `.avi`, `.mkv`, `.m4v` ou `.webm`.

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

## Treinar gestos dinamicos

Como existe apenas 1 video por gesto, primeiro gere variacoes artificiais:

```bash
python gerar_aumentos_movimentos.py --variacoes 40
```

Isso cria:

```text
archive/mov_aug/
```

Depois treine o modelo temporal:

```bash
python treinar_modelo_movimentos.py
```

O treinamento gera:

```text
modelo/libras_movimentos_knn.xml
modelo/movimentos_labels.json
```

Observacao: com apenas 1 video real por gesto, a acuracia de teste e artificial. Para melhorar de verdade, grave mais videos reais de cada gesto, com pessoas, distancias e iluminacoes diferentes.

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
- Movimento dinamico confiante: adiciona o gesto reconhecido, como `Oi`, `Tudo bem` ou `Meu nome e`.
- 2 maos paradas: funciona como Backspace e apaga o ultimo caractere.
- Todas as acoes respeitam o cooldown configurado com `--cooldown`, por padrao `2.0` segundos.

Exemplo:

```bash
python tradutor_libras_tempo_real.py --cooldown 1.5
```

Se quiser rodar apenas o alfabeto estatico:

```bash
python tradutor_libras_tempo_real.py --desativar-movimentos
```

## Observacao sobre letras

A base atual possui as letras:

```text
A B C D E F G I L M N O P Q R S T U V W Y
```

Letras sem imagens na base nao podem ser aprendidas pelo modelo ate que novas amostras sejam adicionadas.
