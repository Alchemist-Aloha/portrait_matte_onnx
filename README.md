# Portrait matte ONNX

On-device alpha matting and BlazeFace landmarks for Flutter. Supply an ONNX asset in your own application and call `initialize` with a `MattingModelSpec`. `extractMatte` returns an 8-bit mask matched to the orientation-normalized source. Use `compositeBackground` to replace the background with a solid color and suppress edge spill. Dispose the engine when it is no longer needed.

## Use from Git

```yaml
dependencies:
  portrait_matte_onnx:
    git: https://github.com/Alchemist-Aloha/portrait_matte_onnx.git
```

Register your model files in the consuming app's Flutter assets. For platform prerequisites and browser runtime initialization, see the [Flutter ONNX Runtime setup](https://pub.dev/packages/flutter_onnxruntime).

```dart
final engine = OnnxPortraitMatteEngine();
try {
  await engine.initialize(MattingModelSpec.modnetPhotographic('assets/models/modnet.onnx'));
  final matte = await engine.extractMatte(photoBytes);
  final png = await engine.compositeBackground(
    sourceImageBytes: photoBytes,
    matte: matte,
    backgroundColor: const Color(0xffffffff),
  );
  await savePng(png);
} finally {
  await engine.dispose();
}
```

If the photo may be sideways or upside down, call `BlazeFaceDetector.detectUpright` first. The result reports the clockwise quarter-turns and can map upright landmarks back to source coordinates. Pass `clockwiseQuarterTurns` to `extractMatte` to run inference on the upright view while keeping the resulting alpha aligned with the original source. Dispose the detector after use.

Native pixel work uses an isolate. On Web, pass a `PixelDispatcher` backed by a Web Worker to move the Dart image kernels off the UI thread. The pure-Dart `portrait_pixels.dart` library exposes `runMattingPixels` for the worker. You supply the model weights and ONNX Runtime Web assets; this package does not download them.

Run `flutter test` from this repository to check tensor preparation and compositing. The tests do not require model files.
