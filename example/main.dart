import 'dart:io';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:portrait_matte_onnx/portrait_pixels.dart';

Future<void> main() async {
  const width = 160;
  const height = 120;
  final source = img.Image(width: width, height: height);
  img.fill(source, color: img.ColorRgb8(202, 166, 106));
  img.fillCircle(
    source,
    x: 80,
    y: 60,
    radius: 35,
    color: img.ColorRgb8(42, 88, 112),
  );

  // Use a known silhouette in place of running ONNX inference.
  final alpha = Uint8List(width * height);
  for (final pixel in source) {
    alpha[pixel.y * width + pixel.x] = pixel.r == 42 ? 255 : 0;
  }
  final [png] = runMattingPixels((
    'matteComposite',
    [img.encodePng(source), width, height, alpha, 0xffe3f2fd, false, .5],
  ));
  final output = await File('matte-example.png').writeAsBytes(png as Uint8List);
  stdout.writeln('Wrote ${output.path} (${width}x$height pixels).');
}
