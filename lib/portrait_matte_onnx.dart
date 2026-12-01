/// On-device portrait alpha matting and short-range face detection.
library;

import 'dart:math' as math;
import 'dart:ui';

import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'portrait_pixels.dart';

import 'src/model_asset_stub.dart'
    if (dart.library.js_interop) 'src/model_asset_web.dart';

export 'portrait_pixels.dart'
    show MattingModelSpec, MatteResult, PixelDispatcher;

/// Interface for a reusable portrait matting session.
abstract interface class PortraitMatteEngine {
  /// Opens the model and replaces any previously initialized session.
  Future<void> initialize(MattingModelSpec spec);

  /// Predicts alpha after an optional clockwise quarter-turn of the
  /// EXIF-normalized input. The result is always in unturned source order.
  Future<MatteResult> extractMatte(
    Uint8List imageBytes, {
    int clockwiseQuarterTurns = 0,
  });

  /// Encodes a PNG over the chosen solid color using a source-aligned matte.
  Future<Uint8List> compositeBackground({
    required Uint8List sourceImageBytes,
    required MatteResult matte,
    required Color backgroundColor,
    bool decontaminateEdges = true,
    double featherRadiusPx = .5,
  });

  /// Releases the current model session.
  Future<void> dispose();
}

/// ONNX Runtime implementation of [PortraitMatteEngine].
class OnnxPortraitMatteEngine implements PortraitMatteEngine {
  /// Creates an engine with an optional custom pixel work dispatcher.
  OnnxPortraitMatteEngine({this.pixels});

  /// Custom dispatcher for preprocessing and compositing, if supplied.
  final PixelDispatcher? pixels;
  _Model? _model;
  late MattingModelSpec _spec;

  @override
  Future<void> initialize(MattingModelSpec spec) async {
    await dispose();
    _spec = spec;
    _model = _Model(spec.modelPath);
    await _model!.session;
  }

  @override
  Future<MatteResult> extractMatte(
    Uint8List imageBytes, {
    int clockwiseQuarterTurns = 0,
  }) async {
    final model = _model;
    if (model == null) throw StateError('Initialize a matting model first.');
    final spec = _spec;
    final turns = clockwiseQuarterTurns % 4;
    final (tensor, geometry) = await _tensor(
      imageBytes,
      spec,
      pixels,
      turns: turns,
    );
    final timer = Stopwatch();
    final alpha = await model.run(tensor, spec.inputSize, (outputs) async {
      final output = outputs.values.first;
      final shape = output.shape;
      if (shape.length < 2) {
        throw StateError('Expected a spatial alpha tensor.');
      }
      return (
        Float32List.fromList((await output.asFlattenedList()).cast<double>()),
        shape.last,
        shape[shape.length - 2],
      );
    }, timer: timer);
    final result = await _dispatch(pixels, 'matteMask', [
      geometry,
      alpha.$1,
      alpha.$2,
      alpha.$3,
      spec.normalizeOutput,
      turns,
    ]);
    return MatteResult(
      width: geometry[turns.isOdd ? 1 : 0],
      height: geometry[turns.isOdd ? 0 : 1],
      alphaChannel: result.single as Uint8List,
      inferenceTime: timer.elapsed,
    );
  }

  @override
  Future<Uint8List> compositeBackground({
    required Uint8List sourceImageBytes,
    required MatteResult matte,
    required Color backgroundColor,
    bool decontaminateEdges = true,
    double featherRadiusPx = .5,
  }) async =>
      (await _dispatch(pixels, 'matteComposite', [
            sourceImageBytes,
            matte.width,
            matte.height,
            matte.alphaChannel,
            backgroundColor.toARGB32(),
            decontaminateEdges,
            featherRadiusPx,
          ])).single
          as Uint8List;

  @override
  Future<void> dispose() async {
    final model = _model;
    _model = null;
    await model?.dispose();
  }
}

class _Model {
  _Model(this._path);
  final String _path;
  Future<OrtSession>? _session;
  Future<OrtSession> get session => _session ??= _open(_path);
  final _pending = <Future<void>>{};
  bool _closed = false;

  static Future<OrtSession> _open(String path) async {
    final runtime = OnnxRuntime();
    if (kIsWeb) {
      return runtime.createSession(
        webModelAssetUrl(path),
        options: OrtSessionOptions(providers: [OrtProvider.WEB_ASSEMBLY]),
      );
    }
    final preferred = switch (defaultTargetPlatform) {
      TargetPlatform.iOS || TargetPlatform.macOS => [OrtProvider.CORE_ML],
      TargetPlatform.android => [OrtProvider.XNNPACK, OrtProvider.NNAPI],
      TargetPlatform.windows => [OrtProvider.DIRECT_ML],
      _ => <OrtProvider>[],
    };
    final available = preferred.isEmpty
        ? const <OrtProvider>[]
        : await runtime.getAvailableProviders();
    for (final provider in preferred.where(available.contains)) {
      try {
        return await runtime.createSessionFromAsset(
          path,
          options: OrtSessionOptions(
            providers: [provider, OrtProvider.CPU],
            intraOpNumThreads: 2,
          ),
        );
      } catch (_) {
        // Continue with a provider that can also run partially supported graphs.
      }
    }
    return runtime.createSessionFromAsset(
      path,
      options: OrtSessionOptions(intraOpNumThreads: 2, interOpNumThreads: 1),
    );
  }

  Future<T> run<T>(
    Float32List data,
    int side,
    Future<T> Function(Map<String, OrtValue>) read, {
    Stopwatch? timer,
  }) async {
    if (_closed) throw StateError('The model is closed.');
    final job = _run(data, side, read, timer);
    final barrier = job.then<void>(
      (_) {},
      onError: (Object _, StackTrace _) {},
    );
    _pending.add(barrier);
    try {
      return await job;
    } finally {
      _pending.remove(barrier);
    }
  }

  Future<T> _run<T>(
    Float32List data,
    int side,
    Future<T> Function(Map<String, OrtValue>) read,
    Stopwatch? timer,
  ) async {
    final handle = await session;
    final input = await OrtValue.fromList(data, [1, 3, side, side]);
    Map<String, OrtValue>? outputs;
    try {
      timer?.start();
      outputs = await handle.run({handle.inputNames.single: input});
      timer?.stop();
      return await read(outputs);
    } finally {
      await Future.wait([
        input.dispose(),
        for (final value in outputs?.values ?? const <OrtValue>[])
          value.dispose(),
      ]);
    }
  }

  Future<void> dispose() async {
    if (_closed) return;
    _closed = true;
    await Future.wait(_pending);
    final pending = _session;
    if (pending == null) return;
    final OrtSession handle;
    try {
      handle = await pending;
    } catch (_) {
      return; // Initialization failed; no handle to release.
    }
    await handle.close();
  }
}

/// Points in the decoded image, with the two eyes ordered left to right as seen.
class PortraitFace {
  /// Creates a detection in decoded pixel coordinates.
  const PortraitFace({
    required this.bounds,
    required this.leftEye,
    required this.rightEye,
    required this.lightingImbalance,
  });

  /// Detected face rectangle in decoded pixel coordinates.
  final Rect bounds;

  /// Center of the eye on the viewer's left.
  final Offset leftEye;

  /// Center of the eye on the viewer's right.
  final Offset rightEye;

  /// Absolute left-to-right mean luminance difference on a scale of 0–1.
  final double lightingImbalance;

  /// Angle of the eye line in degrees, positive clockwise.
  double get rollDegrees =>
      math.atan2(rightEye.dy - leftEye.dy, rightEye.dx - leftEye.dx) *
      180 /
      math.pi;
}

/// The upright model view of a face and its transform back to the
/// EXIF-normalized source. Coordinates are measured from image edges.
class OrientedPortraitFace {
  /// Describes an upright detection in a source rotated by zero to three turns.
  const OrientedPortraitFace(
    this.face,
    this.clockwiseQuarterTurns,
    this.sourceSize,
  );

  /// Face geometry in the upright model view.
  final PortraitFace face;

  /// Number of clockwise quarter-turns from the source to the upright view.
  final int clockwiseQuarterTurns;

  /// Decoded source dimensions before applying the detected turn.
  final Size sourceSize;

  /// Maps a point from the upright view to the EXIF-normalized source.
  Offset sourcePoint(Offset point) => switch (clockwiseQuarterTurns) {
    1 => Offset(point.dy, sourceSize.height - point.dx),
    2 => Offset(sourceSize.width - point.dx, sourceSize.height - point.dy),
    3 => Offset(sourceSize.width - point.dy, point.dx),
    _ => point,
  };

  /// Viewer-left eye from the upright face, mapped back to the source.
  Offset get leftEye => sourcePoint(face.leftEye);

  /// Viewer-right eye from the upright face, mapped back to the source.
  Offset get rightEye => sourcePoint(face.rightEye);
}

/// BlazeFace short-range detector. Returns null unless exactly one face is found.
class BlazeFaceDetector {
  /// Creates a detector backed by a short-range BlazeFace ONNX asset.
  BlazeFaceDetector(String assetPath, {this.pixels})
    : _model = _Model(assetPath);

  /// Custom dispatcher for model input preparation, if supplied.
  final PixelDispatcher? pixels;
  final _Model _model;
  static const _input = MattingModelSpec(
    modelPath: '',
    inputSize: 128,
    channelMean: [.5, .5, .5],
    channelStd: [.5, .5, .5],
  );

  /// Detects a single face after EXIF normalization, without trying rotations.
  Future<PortraitFace?> detect(Uint8List bytes) async {
    final (tensor, geometry) = await _tensor(bytes, _input, pixels);
    return (await _infer(tensor, geometry))?.face;
  }

  /// Checks upright first, then quarter-turn views if needed. A rotated view
  /// must show one confident face with the mouth below the eyes.
  Future<OrientedPortraitFace?> detectUpright(Uint8List bytes) async {
    final (tensor, geometry) = await _tensor(bytes, _input, pixels);
    final sourceSize = Size(geometry[0].toDouble(), geometry[1].toDouble());
    final original = await _infer(tensor, geometry);
    if (original != null && original.upright && original.score >= .8) {
      return OrientedPortraitFace(original.face, 0, sourceSize);
    }
    var best = (original?.upright ?? false) ? original : null;
    var bestTurn = 0;
    for (final turn in const [1, 3, 2]) {
      final rotated = await _dispatch(pixels, 'turnModelInput', [
        tensor,
        geometry,
        turn,
      ]);
      final result = await _infer(
        rotated.first as Float32List,
        (rotated.last as List).cast<int>(),
      );
      if (result != null &&
          result.upright &&
          result.score >= .7 &&
          (best == null || result.score > best.score + .05)) {
        best = result;
        bestTurn = turn;
      }
    }
    return best == null
        ? null
        : OrientedPortraitFace(best.face, bestTurn, sourceSize);
  }

  Future<_FaceDetection?> _infer(Float32List tensor, List<int> geometry) async {
    final data = await _model.run(tensor, 128, (outputs) async {
      final boxes = outputs.values.singleWhere((v) => v.shape.last == 16);
      final scores = outputs.values.singleWhere((v) => v.shape.last == 1);
      return (await boxes.asFlattenedList(), await scores.asFlattenedList());
    });
    return _readFace(tensor, geometry, data);
  }

  /// Releases the face detector's ONNX session.
  Future<void> dispose() => _model.dispose();
}

typedef _FaceDetection = ({PortraitFace face, double score, bool upright});

_FaceDetection? _readFace(
  Float32List tensor,
  List<int> geometry,
  (List<dynamic>, List<dynamic>) data,
) {
  final [width, height, size, px, py, fittedWidth, fittedHeight] = geometry;
  final (boxes, scores) = data;
  final candidates =
      <({double score, Rect rect, Offset left, Offset right, Offset mouth})>[];
  Offset point(double x, double y) =>
      Offset((x - px) * width / fittedWidth, (y - py) * height / fittedHeight);
  for (var i = 0; i < 896; i++) {
    final logit = (scores[i] as num).toDouble();
    if (logit < 0) continue;
    final small = i < 512;
    final cell = small ? i ~/ 2 : (i - 512) ~/ 6;
    final stride = small ? 8 : 16, cols = small ? 16 : 8;
    final x = (cell % cols + .5) * stride, y = (cell ~/ cols + .5) * stride;
    double raw(int j) => (boxes[16 * i + j] as num).toDouble();
    final rect = Rect.fromPoints(
      point(x + raw(0) - raw(2) / 2, y + raw(1) - raw(3) / 2),
      point(x + raw(0) + raw(2) / 2, y + raw(1) + raw(3) / 2),
    );
    candidates.add((
      score: 1 / (1 + math.exp(-logit)),
      rect: rect,
      left: point(x + raw(4), y + raw(5)),
      right: point(x + raw(6), y + raw(7)),
      mouth: point(x + raw(10), y + raw(11)),
    ));
  }
  if (candidates.isEmpty) return null;
  candidates.sort((a, b) => b.score.compareTo(a.score));
  final anchor = candidates.first.rect;
  var total = 0.0;
  var tl = Offset.zero,
      br = Offset.zero,
      left = Offset.zero,
      right = Offset.zero,
      mouth = Offset.zero;
  for (final c in candidates) {
    final intersection = anchor.intersect(c.rect);
    final area = intersection.isEmpty
        ? 0.0
        : intersection.width * intersection.height;
    final iou =
        area /
        (anchor.width * anchor.height + c.rect.width * c.rect.height - area);
    if (iou <= .3) {
      if (c.score >= .65) return null;
      continue;
    }
    tl += c.rect.topLeft * c.score;
    br += c.rect.bottomRight * c.score;
    left += c.left * c.score;
    right += c.right * c.score;
    mouth += c.mouth * c.score;
    total += c.score;
  }
  if (total == 0) return null;
  final bounds = Rect.fromPoints(tl / total, br / total);
  left /= total;
  right /= total;
  final eyes = right - left;
  final belowEyes = mouth / total - (left + right) / 2;
  final upright =
      eyes.dx > eyes.dy.abs() &&
      belowEyes.dy > bounds.height * .12 &&
      (eyes.dx * belowEyes.dy - eyes.dy * belowEyes.dx) >
          eyes.distance * bounds.height * .12;
  final center = bounds.center;
  double luminance(int sign) {
    var sum = 0.0;
    for (var y = 0; y < 5; y++) {
      for (var x = 0; x < 5; x++) {
        final tx =
            ((center.dx + sign * (.05 + .065 * x) * bounds.width) *
                        fittedWidth /
                        width +
                    px)
                .round()
                .clamp(0, size - 1);
        final ty =
            ((center.dy + (-.08 + .065 * y) * bounds.height) *
                        fittedHeight /
                        height +
                    py)
                .round()
                .clamp(0, size - 1);
        final i = ty * size + tx, plane = size * size;
        sum +=
            .5 +
            .5 *
                (.2126 * tensor[i] +
                    .7152 * tensor[i + plane] +
                    .0722 * tensor[i + 2 * plane]);
      }
    }
    return sum / 25;
  }

  return (
    face: PortraitFace(
      bounds: bounds,
      leftEye: left,
      rightEye: right,
      lightingImbalance: (luminance(-1) - luminance(1)).abs(),
    ),
    score: candidates.first.score,
    upright: upright,
  );
}

Future<List<Object?>> _dispatch(
  PixelDispatcher? pixels,
  String task,
  List<Object?> data,
) => pixels != null
    ? pixels(task, data)
    : compute(runMattingPixels, (task, data));

Future<(Float32List, List<int>)> _tensor(
  Uint8List bytes,
  MattingModelSpec spec,
  PixelDispatcher? pixels, {
  int turns = 0,
}) async {
  final result = await _dispatch(pixels, 'matteTensor', [
    bytes,
    spec.inputSize,
    spec.channelMean,
    spec.channelStd,
    turns,
  ]);
  return (result.first as Float32List, (result.last as List).cast<int>());
}
