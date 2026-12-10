# 다이어그램 소스

`images/*.jpg` 아키텍처 다이어그램의 HTML/CSS 소스입니다. 그림을 고칠 때는 이 소스를 수정한 뒤 다시 렌더링합니다.

```bash
images/src/render.sh                      # 전체 렌더링
images/src/render.sh agent-arch           # 특정 그림만 (images/src/agent-arch.html → images/agent-arch.jpg)
```

- 1408x768 캔버스를 2배 해상도(2816x1536)로 Chrome headless에서 캡처한 뒤 `sips`로 JPG 변환합니다 (macOS).
- `style.css`: 공통 스타일 · `arrows.js`: 요소 id 간 화살표 연결 (`connect(from, to, {...})`).
- 교체 전 원본 이미지는 `images/backup/`에 있습니다.
