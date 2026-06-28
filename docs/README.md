# Libras IA Web

Versao mobile em site estatico para GitHub Pages, focada no alfabeto estatico em Libras.

## Publicar no GitHub Pages

No repositorio `charliekuster/Libras-IA`:

1. Abra `Settings`.
2. Entre em `Pages`.
3. Em `Build and deployment`, escolha `Deploy from a branch`.
4. Em `Branch`, selecione `main` e a pasta `/docs`.
5. Salve.

Depois de alguns minutos, o site fica em:

```text
https://charliekuster.github.io/Libras-IA/
```

## Arquivos principais

- `index.html`: tela do app.
- `styles.css`: layout mobile.
- `app.js`: camera, MediaPipe Hands e KNN de letras no navegador.
- `modelos/`: modelo de maos do MediaPipe e modelo KNN das letras.
