# Portrait matte ONNX

On-device alpha matting and BlazeFace landmarks for Flutter. Supply an ONNX asset in your own application and call `initialize` with a `MattingModelSpec`. `extractMatte` returns an 8-bit mask matched to the orientation-normalized source. Use `compositeBackground` to replace the background with a solid color and suppress edge spill. Dispose the engine when it is no longer needed.

## Install

```sh
flutter pub add portrait_matte_onnx
```

Register your ONNX model in the consuming app's `pubspec.yaml`. Choose weights
whose license allows your intended use; this package doesn't bundle or download
weights. Use the MODNet preset with a compatible photographic MODNet export:

```yaml
flutter:
  assets:
    - assets/models/modnet.onnx
```

For native prerequisites and browser runtime initialization, see
[Flutter ONNX Runtime setup](https://pub.dev/packages/flutter_onnxruntime).
Web apps must initialize ONNX Runtime Web before loading a model.

```dart
import 'dart:typed_data';
import 'dart:ui';

import 'package:portrait_matte_onnx/portrait_matte_onnx.dart';

Future<Uint8List> replaceBackground(Uint8List photoBytes) async {
  final engine = OnnxPortraitMatteEngine();
  try {
    await engine.initialize(
      MattingModelSpec.modnetPhotographic('assets/models/modnet.onnx'),
    );
    final matte = await engine.extractMatte(photoBytes);
    return await engine.compositeBackground(
      sourceImageBytes: photoBytes,
      matte: matte,
      backgroundColor: const Color(0xffffffff),
    );
  } finally {
    await engine.dispose();
  }
}
```

For photos that may be sideways or upside down, register a compatible
BlazeFace short-range ONNX asset and call `BlazeFaceDetector.detectUpright`
first. The detector expects a 128 × 128 input and the short-range box and score
tensors. The result reports the clockwise quarter-turns and maps upright
landmarks back to source coordinates. Pass those turns to `extractMatte` to run
inference upright while keeping the alpha mask aligned with the original source.
Dispose the detector after use.

Native pixel work uses an isolate. On Web, pass a `PixelDispatcher` backed by a Web Worker to move the Dart image kernels off the UI thread. The pure-Dart `portrait_pixels.dart` library exposes `runMattingPixels` for the worker. You supply the model weights and ONNX Runtime Web assets; this package does not download them.

## Try the example

The example composites a generated image using a known alpha mask. It exercises
the same Dart compositor without model files or a platform plugin session. From
the package root:

```sh
flutter pub get
dart example/main.dart
```

This writes `matte-example.png` in the current directory. Run `flutter test`
from the package root to check tensor preparation and compositing.
