/// Portable portrait image kernels for native isolates and browser workers.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Runs a named pixel operation away from the UI thread.
typedef PixelDispatcher =
    Future<List<Object?>> Function(String task, List<Object?> data);

/// Task entrypoint shared by Dart isolates and browser workers. Only primitive
/// lists and typed buffers cross the worker boundary.
List<Object?> runMattingPixels((String, List<Object?>) job) {
  final (task, data) = job;
  return switch (task) {
    'matteTensor' => _tensorTask(data),
    'turnModelInput' => _turnModelInput(
      data[0] as Float32List,
      _geometry(data[1] as List),
      data[2] as int,
    ),
    'matteMask' => [
      _mask((
        _geometry(data[0] as List),
        (data[1] as List, data[2] as int, data[3] as int),
        data[4] as bool,
        data.length > 5 ? data[5] as int : 0,
      )),
    ],
    'matteComposite' => [
      _composite((
        data[0] as Uint8List,
        MatteResult(
          width: data[1] as int,
          height: data[2] as int,
          alphaChannel: data[3] as Uint8List,
          inferenceTime: Duration.zero,
        ),
        data[4] as int,
        data[5] as bool,
        (data[6] as num).toDouble(),
      )),
    ],
    _ => throw ArgumentError.value(
      task,
      'task',
      'Unknown matting pixel operation',
    ),
  };
}

List<Object?> _tensorTask(List<Object?> data) {
  final spec = MattingModelSpec(
    modelPath: '',
    inputSize: data[1] as int,
    channelMean: (data[2] as List).cast<double>(),
    channelStd: (data[3] as List).cast<double>(),
  );
  final prepared = _prepare((data[0] as Uint8List, spec));
  final turns = data.length > 4 ? (data[4] as int) % 4 : 0;
  return _turnModelInput(prepared.tensor, prepared.geometry, turns);
}

// Rotate the letterboxed tensor and its content rectangle together. The
// padding can differ by one pixel on opposite sides.
List<Object?> _turnModelInput(Float32List tensor, _Geometry g, int turns) {
  final n = g.size;
  if (turns == 0) {
    return [
      tensor,
      [g.width, g.height, n, g.x, g.y, g.fittedWidth, g.fittedHeight],
    ];
  }
  final plane = n * n;
  final rotated = Float32List(tensor.length);
  for (var y = 0; y < n; y++) {
    for (var x = 0; x < n; x++) {
      final i = y * n + x;
      final j = switch (turns) {
        1 => x * n + (n - 1 - y),
        2 => plane - 1 - i,
        _ => (n - 1 - x) * n + y,
      };
      rotated[j] = tensor[i];
      rotated[j + plane] = tensor[i + plane];
      rotated[j + 2 * plane] = tensor[i + 2 * plane];
    }
  }
  final w = g.fittedWidth, h = g.fittedHeight;
  final (x, y) = switch (turns) {
    1 => (n - g.y - h, g.x),
    2 => (n - g.x - w, n - g.y - h),
    _ => (g.y, n - g.x - w),
  };
  return [
    rotated,
    if (turns.isOdd)
      [g.height, g.width, n, x, y, h, w]
    else
      [g.width, g.height, n, x, y, w, h],
  ];
}

_Geometry _geometry(List data) => (
  width: data[0] as int,
  height: data[1] as int,
  size: data[2] as int,
  x: data[3] as int,
  y: data[4] as int,
  fittedWidth: data[5] as int,
  fittedHeight: data[6] as int,
);

/// Model asset, input side length, and RGB normalization for NCHW tensors.
class MattingModelSpec {
  /// Describes the asset path and normalization required by an ONNX export.
  const MattingModelSpec({
    required this.modelPath,
    required this.inputSize,
    required this.channelMean,
    required this.channelStd,
    this.normalizeOutput = false,
  });

  /// Uses the 512-pixel photographic MODNet input and normalization.
  factory MattingModelSpec.modnetPhotographic(String assetPath) =>
      MattingModelSpec(
        modelPath: assetPath,
        inputSize: 512,
        channelMean: const [.5, .5, .5],
        channelStd: const [.5, .5, .5],
      );

  /// Uses the 320-pixel U2-Net Lite input and normalization.
  factory MattingModelSpec.u2NetLite(String assetPath) => MattingModelSpec(
    modelPath: assetPath,
    inputSize: 320,
    channelMean: const [.485, .456, .406],
    channelStd: const [.229, .224, .225],
    normalizeOutput: true,
  );

  /// Flutter asset path for the ONNX model.
  final String modelPath;

  /// Width and height of the square model input tensor.
  final int inputSize;

  /// Mean subtracted from each red, green, and blue input channel.
  final List<double> channelMean;

  /// Standard deviation used to scale each RGB channel after subtracting its mean.
  final List<double> channelStd;

  /// Whether to scale the model output between its minimum and maximum.
  final bool normalizeOutput;
}

/// Row-major 8-bit alpha at the decoded input's orientation and dimensions.
class MatteResult {
  /// Creates a source-aligned alpha mask with its inference duration.
  const MatteResult({
    required this.width,
    required this.height,
    required this.alphaChannel,
    required this.inferenceTime,
  });

  /// Number of pixels in each row of the mask.
  final int width;

  /// Number of rows in the mask.
  final int height;

  /// One byte per source pixel in row-major order, from 0 to 255.
  final Uint8List alphaChannel;

  /// Time spent executing the model and reading its output.
  final Duration inferenceTime;
}

typedef _Geometry = ({
  int width,
  int height,
  int size,
  int x,
  int y,
  int fittedWidth,
  int fittedHeight,
});
typedef _Prepared = ({Float32List tensor, _Geometry geometry});

_Prepared _prepare((Uint8List bytes, MattingModelSpec spec) input) {
  final (bytes, spec) = input;
  final source = _decode(bytes);
  final side = spec.inputSize;
  final scale = side / math.max(source.width, source.height);
  final width = math.max(1, (source.width * scale).round());
  final height = math.max(1, (source.height * scale).round());
  final left = (side - width) ~/ 2, top = (side - height) ~/ 2;
  final small = img.copyResize(
    source,
    width: width,
    height: height,
    interpolation: img.Interpolation.linear,
  );
  final plane = side * side;
  final tensor = Float32List(plane * 3);
  final mean = spec.channelMean, std = spec.channelStd;
  for (var c = 0; c < 3; c++) {
    tensor.fillRange(c * plane, (c + 1) * plane, -mean[c] / std[c]);
  }
  for (final p in small) {
    final i = (p.y + top) * side + p.x + left;
    tensor[i] = (p.rNormalized - mean[0]) / std[0];
    tensor[i + plane] = (p.gNormalized - mean[1]) / std[1];
    tensor[i + 2 * plane] = (p.bNormalized - mean[2]) / std[2];
  }
  return (
    tensor: tensor,
    geometry: (
      width: source.width,
      height: source.height,
      size: side,
      x: left,
      y: top,
      fittedWidth: width,
      fittedHeight: height,
    ),
  );
}

img.Image _decode(Uint8List bytes) {
  final source = img.decodeImage(bytes);
  if (source == null)
    throw const FormatException('Could not decode the portrait.');
  return img.bakeOrientation(source);
}

Uint8List _mask(
  (
    _Geometry geometry,
    (List<dynamic>, int, int) alpha,
    bool normalize,
    int turns,
  )
  input,
) {
  final (g, (values, width, height), normalize, turns) = input;
  if (values.length < width * height) {
    throw StateError('Incomplete alpha tensor.');
  }
  var min = 0.0, max = 1.0;
  if (normalize) {
    min = double.infinity;
    max = double.negativeInfinity;
    for (var i = 0; i < width * height; i++) {
      final a = (values[i] as num).toDouble();
      min = math.min(min, a);
      max = math.max(max, a);
    }
    if (max - min < 1e-7) {
      min = 0;
      max = 1;
    }
  }
  final out = Uint8List(g.width * g.height);
  for (var y = 0; y < g.height; y++) {
    final sy =
        ((g.y + (y + .5) * g.fittedHeight / g.height) * height / g.size - .5)
            .clamp(0.0, height - 1.0);
    final iy = sy.floor(), jy = math.min(iy + 1, height - 1), fy = sy - iy;
    for (var x = 0; x < g.width; x++) {
      final sx =
          ((g.x + (x + .5) * g.fittedWidth / g.width) * width / g.size - .5)
              .clamp(0.0, width - 1.0);
      final ix = sx.floor(), jx = math.min(ix + 1, width - 1), fx = sx - ix;
      final a =
          (values[iy * width + ix] as num) * (1 - fx) +
          (values[iy * width + jx] as num) * fx;
      final b =
          (values[jy * width + ix] as num) * (1 - fx) +
          (values[jy * width + jx] as num) * fx;
      // Scatter straight into source order so the preview, brush and export
      // all keep their original coordinate system.
      final i = switch (turns) {
        1 => (g.width - 1 - x) * g.height + y,
        2 => out.length - 1 - (y * g.width + x),
        3 => x * g.height + (g.height - 1 - y),
        _ => y * g.width + x,
      };
      out[i] =
          (((a * (1 - fy) + b * fy - min) / (max - min)).clamp(0.0, 1.0) * 255)
              .round();
    }
  }
  return out;
}

Uint8List _composite((Uint8List, MatteResult, int, bool, double) input) {
  final (bytes, matte, color, despill, feather) = input;
  final source = _decode(bytes);
  if (source.width != matte.width || source.height != matte.height) {
    throw ArgumentError('Matte dimensions do not match the source.');
  }
  final out = img.Image(
    width: source.width,
    height: source.height,
    numChannels: 3,
  );
  for (final p in out) {
    final (r, g, b) = samplePortrait(
      source,
      p.x.toDouble(),
      p.y.toDouble(),
      alpha: matte.alphaChannel,
      alphaWidth: matte.width,
      alphaHeight: matte.height,
      background: color,
      spill: despill ? 1 : 0,
      feather: feather,
    );
    p.setRgb(r, g, b);
  }
  return img.encodePng(out);
}

/// Samples source RGB and optional working-resolution matte at a source pixel.
/// For soft edges, borrows color from nearby opaque foreground pixels only.
(int, int, int) samplePortrait(
  img.Image source,
  double x,
  double y, {
  Uint8List? alpha,
  int alphaWidth = 0,
  int alphaHeight = 0,
  int background = 0xffffffff,
  double spill = 1,
  double feather = .5,
  double brightness = 0,
}) {
  x = x.clamp(0.0, source.width - 1.0);
  y = y.clamp(0.0, source.height - 1.0);
  final br = (background >> 16) & 255,
      bg = (background >> 8) & 255,
      bb = background & 255;
  double opacity = 1, ax = 0, ay = 0;
  if (alpha != null) {
    ax = (x + .5) * alphaWidth / source.width - .5;
    ay = (y + .5) * alphaHeight / source.height - .5;
    double get(double x, double y) =>
        _alphaAt(alpha, alphaWidth, alphaHeight, x, y);
    opacity = get(ax, ay);
    if (feather > 0 && opacity > .012 && opacity < .988) {
      opacity =
          .5 * opacity +
          .125 *
              (get(ax - feather, ay) +
                  get(ax + feather, ay) +
                  get(ax, ay - feather) +
                  get(ax, ay + feather));
    }
    if (opacity <= 0) return (br, bg, bb);
  }
  final p = source.getPixelInterpolate(
    x,
    y,
    interpolation: img.Interpolation.linear,
  );
  var r = (p.rNormalized * 255).toDouble(),
      g = (p.gNormalized * 255).toDouble(),
      b = (p.bNormalized * 255).toDouble();
  if (alpha != null && opacity > .05 && opacity < .95 && spill > 0) {
    for (final radius in [2, 4, 7, 12]) {
      var n = 0, sr = 0.0, sg = 0.0, sb = 0.0;
      for (final (dx, dy) in _directions) {
        final xx = (ax + dx * radius).round(), yy = (ay + dy * radius).round();
        if (xx < 0 ||
            yy < 0 ||
            xx >= alphaWidth ||
            yy >= alphaHeight ||
            alpha[yy * alphaWidth + xx] < 243)
          continue;
        final q = source.getPixelSafe(
          ((xx + .5) * source.width / alphaWidth).floor(),
          ((yy + .5) * source.height / alphaHeight).floor(),
        );
        sr += q.rNormalized;
        sg += q.gNormalized;
        sb += q.bNormalized;
        n++;
      }
      if (n == 0) continue;
      final mixing = (1 - opacity) * spill;
      r += (sr * 255 / n - r) * mixing;
      g += (sg * 255 / n - g) * mixing;
      b += (sb * 255 / n - b) * mixing;
      break;
    }
  }
  int channel(double foreground, int back) =>
      ((foreground + 255 * brightness).clamp(0.0, 255.0) * opacity +
              back * (1 - opacity))
          .round();
  return (channel(r, br), channel(g, bg), channel(b, bb));
}

const _directions = [
  (1, 0),
  (-1, 0),
  (0, 1),
  (0, -1),
  (1, 1),
  (1, -1),
  (-1, 1),
  (-1, -1),
];

double _alphaAt(Uint8List alpha, int width, int height, double x, double y) {
  x = x.clamp(0.0, width - 1.0);
  y = y.clamp(0.0, height - 1.0);
  final ix = x.floor(),
      iy = y.floor(),
      jx = math.min(ix + 1, width - 1),
      jy = math.min(iy + 1, height - 1);
  final fx = x - ix, fy = y - iy;
  return ((alpha[iy * width + ix] * (1 - fx) + alpha[iy * width + jx] * fx) *
              (1 - fy) +
          (alpha[jy * width + ix] * (1 - fx) + alpha[jy * width + jx] * fx) *
              fy) /
      255;
}
