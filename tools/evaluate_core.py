"""Reproducible benchmark for FITSCENE's core garment recognition & attribute pipeline.

Runs the local DeepFashion2-trained YOLO26n-seg ONNX model and HSV/edge attribute
analyzer against the bundled product sprite sheet (12 garments with known labels)
and sample closet image, writing a Markdown report to artifacts/core-evaluation.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.attributes import analyze_garment_attributes
from server.fashion_onnx import FashionDetector

GROUND_TRUTH = [
    # (sprite_idx, name, category, colors, pattern, supported_by_deepfashion2)
    (0, '남색 체크 셔츠', '긴팔', ['파란 계열', '검정'], '체크', True),
    (1, '화이트 코튼 티셔츠', '반팔', ['흰색'], '무지', True),
    (2, '아이보리 니트', '긴팔', ['흰색', '베이지'], '무지', True),
    (3, '브릭 체크 셔츠', '긴팔', ['빨간 계열', '흰색'], '체크', True),
    (4, '베이지 와이드 팬츠', '긴바지', ['베이지'], '무지', True),
    (5, '클래식 블루 데님', '긴바지', ['파란 계열'], '무지', True),
    (6, '네이비 슬랙스', '긴바지', ['파란 계열', '검정'], '무지', True),
    (7, '블랙 쇼츠', '반바지', ['검정'], '무지', True),
    (8, '네이비 A라인 스커트', '치마', ['파란 계열'], '무지', True),
    (9, '화이트 스니커즈', '신발', ['흰색'], '무지', False),
    (10, '세이지 코튼 재킷', '아우터', ['초록 계열'], '무지', True),
    (11, '크림 테일러드 재킷', '아우터', ['베이지', '흰색'], '무지', True),
]


def main() -> None:
    weights = ROOT / 'models' / 'fashion.onnx'
    if not weights.is_file():
        raise SystemExit(f'Missing ONNX weights at {weights}')

    detector = FashionDetector(weights)
    products_path = ROOT / 'public' / 'assets' / 'products.png'
    closet_path = ROOT / 'public' / 'assets' / 'closet.png'
    provenance = json.loads((ROOT / 'models' / 'provenance.json').read_text(encoding='utf-8'))

    sheet = Image.open(products_path).convert('RGB')
    tile_w, tile_h = sheet.width // 4, sheet.height // 3

    rows = []
    latencies = []
    supported_total = 0
    detected_supported = 0
    category_correct = 0
    color_overlap_correct = 0
    pattern_correct = 0

    for idx, name, gt_cat, gt_colors, gt_pattern, df2_supported in GROUND_TRUTH:
        col, row = idx % 4, idx // 4
        tile = sheet.crop((col * tile_w, row * tile_h, (col + 1) * tile_w, (row + 1) * tile_h))
        t0 = time.perf_counter()
        preds = detector.predict(tile)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        latencies.append(ms)

        if preds:
            best = preds[0]
            pred_cat = best['label']
            pred_conf = best['confidence']
            pred_colors = best['colors']
            pred_pattern = best['pattern']
            source = 'YOLO+Mask'
        else:
            attrs = analyze_garment_attributes(tile)
            pred_cat = '미검출'
            pred_conf = 0.0
            pred_colors = attrs['colors']
            pred_pattern = attrs['pattern']
            source = 'Fallback'

        if df2_supported:
            supported_total += 1
            if preds:
                detected_supported += 1
                if pred_cat == gt_cat:
                    category_correct += 1

        color_hit = bool(set(gt_colors) & set(pred_colors))
        if color_hit:
            color_overlap_correct += 1
        pat_hit = pred_pattern == gt_pattern
        if pat_hit:
            pattern_correct += 1

        rows.append({
            'name': name,
            'gt_cat': gt_cat,
            'pred_cat': pred_cat,
            'conf': pred_conf,
            'gt_colors': ', '.join(gt_colors),
            'pred_colors': ', '.join(pred_colors),
            'color_hit': color_hit,
            'gt_pattern': gt_pattern,
            'pred_pattern': pred_pattern,
            'pat_hit': pat_hit,
            'ms': ms,
            'df2_supported': df2_supported,
            'source': source,
        })

    # Full closet image test
    closet_img = Image.open(closet_path).convert('RGB')
    t0 = time.perf_counter()
    closet_preds = detector.predict(closet_img)
    closet_ms = round((time.perf_counter() - t0) * 1000, 1)

    avg_ms = round(sum(latencies) / len(latencies), 1)
    report_lines = [
        '# FITSCENE 핵심 인식·분류 정량 평가 리포트',
        '',
        '## 1. 모델 및 학습 데이터셋 명세',
        f"- **모델 아키텍처**: `{provenance['architecture_in_onnx_metadata']}` (416×416 입력, CPU ONNX Runtime)",
        f"- **원본 학습 데이터셋**: **DeepFashion2** (CVPR 2019, 491K 이미지 / 801K 의류 인스턴스 / 13개 의류 클래스)",
        f"- **고정 가중치 출처**: `{provenance['repository']}` (revision `{provenance['revision'][:12]}`)",
        f"- **SHA-256**: `{provenance['sha256']}`",
        f"- **라이선스 확인 메모**: 모델 카드(`{provenance['license_declared_by_author']}`) vs ONNX 메타데이터(`{provenance['license_in_onnx_metadata']}`) 상이 -> 학습/시연용 로컬 검증에 한정, 재배포 전 조건 확인 필요",
        '',
        '## 2. 단일 의류 12벌 샘플 벤치마크 (`public/assets/products.png`)',
        '',
        '> 주의: 본 결과는 앱 내장 시연 샘플 12벌 기준의 재현 가능한 베이스라인이며, 실제 사용자 촬영 평가셋(최소 30장 이상, 중복 의류 분리) 측정 전 사전 기준선으로 활용합니다.',
        '',
        f"- **DeepFashion2 지원 클래스 탐지율**: {detected_supported}/{supported_total} ({round(detected_supported/supported_total*100, 1)}%)",
        f"- **DeepFashion2 지원 클래스 종류 정확도**: {category_correct}/{supported_total} ({round(category_correct/supported_total*100, 1)}%)",
        f"- **미지원 클래스(신발)**: DeepFashion2 13클래스에 신발 미포함 -> UI 직접 등록/보완 대상임을 명시",
        f"- **다중 색상 일치율 (GT 색상 1개 이상 일치)**: {color_overlap_correct}/{len(rows)} ({round(color_overlap_correct/len(rows)*100, 1)}%)",
        f"- **패턴 자동 제안 정확도**: {pattern_correct}/{len(rows)} ({round(pattern_correct/len(rows)*100, 1)}%)",
        f"- **평균 CPU 추론 시간**: {avg_ms} ms / 이미지",
        '',
        '| 의류명 | 정답 종류 | 예측 종류 (신뢰도) | 정답 색상 | 예측 색상 | 색상 일치 | 정답 패턴 | 예측 패턴 | 패턴 일치 | 지연(ms) |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for r in rows:
        conf_str = f"{r['pred_cat']} ({int(r['conf']*100)}%)" if r['conf'] > 0 else r['pred_cat']
        report_lines.append(
            f"| {r['name']} | {r['gt_cat']} | {conf_str} | {r['gt_colors']} | {r['pred_colors']} | {'O' if r['color_hit'] else 'X'} | {r['gt_pattern']} | {r['pred_pattern']} | {'O' if r['pat_hit'] else 'X'} | {r['ms']} |"
        )

    report_lines.extend([
        '',
        '## 3. 전체 옷장 사진 탐지 벤치마크 (`public/assets/closet.png`)',
        '',
        f"- **탐지된 의류 수**: {len(closet_preds)}개 (추론 시간: {closet_ms} ms)",
        f"- **신뢰도 55% 미만(확인 필요) 항목**: {sum(1 for b in closet_preds if b.get('low_confidence'))}개",
        '',
        '| # | 예측 종류 | DeepFashion2 클래스 | 신뢰도 | 자동 추출 색상 | 자동 제안 패턴 | 확인 필요 |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ])
    for i, b in enumerate(closet_preds, 1):
        report_lines.append(
            f"| {i} | {b['label']} | `{b['class_name']}` | {int(b['confidence']*100)}% | {', '.join(b['colors'])} | {b['pattern']} | {'확인 필요' if b.get('low_confidence') else '통과'} |"
        )

    out_path = ROOT / 'artifacts' / 'core-evaluation.md'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(report_lines) + '\n', encoding='utf-8')
    print(f'Wrote {out_path}')
    print(f'Supported detect: {detected_supported}/{supported_total}, Cat acc: {category_correct}/{supported_total}, Color: {color_overlap_correct}/{len(rows)}, Pattern: {pattern_correct}/{len(rows)}, Avg ms: {avg_ms}, Closet boxes: {len(closet_preds)} ({closet_ms}ms)')


if __name__ == '__main__':
    main()
