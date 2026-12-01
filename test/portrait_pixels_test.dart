import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:portrait_matte_onnx/portrait_pixels.dart';

void main() {
  test('letterbox padding is removed before alpha is scaled to the source', () {
    final photo = img.Image(width: 4, height: 2, numChannels: 3);
    img.fill(photo, color: img.ColorRgb8(255, 0, 0));
    final [tensor, geometry] = runMattingPixels((
      'matteTensor',
      [
        img.encodePng(photo),
        4,
        [.5, .5, .5],
        [.5, .5, .5],
      ],
    ));
    expect((tensor as Float32List)[0], -1);
    expect(tensor[4], 1);
    final flat = Float32List.fromList([
      0,
      0,
      0,
      0,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      0,
      0,
      0,
      0,
    ]);
    final matte = runMattingPixels((
      'matteMask',
      [geometry, flat, 4, 4, false],
    )).single;
    expect(matte, List<int>.filled(8, 255));
  });

  test('a quarter-turned model mask returns to the original pixel order', () {
    final photo = img.Image(width: 3, height: 2, numChannels: 3);
    for (final p in photo) {
      p.setRgb(p.x == 0 && p.y == 1 ? 255 : 0, 0, 0);
    }
    final png = img.encodePng(photo);
    for (final (turn, index) in [(1, 1), (2, 5), (3, 7)]) {
      final [tensor, geometry] = runMattingPixels((
        'matteTensor',
        [
          png,
          3,
          [.5, .5, .5],
          [.5, .5, .5],
          turn,
        ],
      ));
      final plane = (tensor as Float32List).sublist(0, 9);
      expect(plane[index], 1);
      expect(plane.where((p) => p == 1), hasLength(1));
      final matte = runMattingPixels((
        'matteMask',
        [
          geometry,
          [for (final v in plane) (1 + v) / 2],
          3,
          3,
          false,
          turn,
        ],
      )).single;
      expect(matte, [0, 0, 0, 255, 0, 0]);
    }
  });

  test(
    'color replacement preserves opaque foreground and clears transparent pixels',
    () {
      final photo = img.Image(width: 2, height: 1, numChannels: 3);
      img.fill(photo, color: img.ColorRgb8(192, 128, 64));
      final bytes =
          runMattingPixels((
                'matteComposite',
                [
                  img.encodePng(photo),
                  2,
                  1,
                  Uint8List.fromList([0, 255]),
                  0xffe3f2fd,
                  true,
                  0.0,
                ],
              )).single
              as Uint8List;
      final result = img.decodePng(bytes)!;
      expect(result.getPixel(0, 0).r, 227);
      expect(result.getPixel(0, 0).g, 242);
      expect(result.getPixel(1, 0).r, 192);
      expect(result.getPixel(1, 0).g, 128);
    },
  );
}
