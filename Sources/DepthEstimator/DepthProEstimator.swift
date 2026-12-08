//
//  DepthProEstimator.swift
//  DepthEstimator
//
//  Created by David Sherlock on 2026.
//
//  Apple's Depth Pro 2 (Hu et al., 2026) through Apple's own Core ML packages
//  (huggingface.co/apple/DepthPro2-coreml), run as published: nothing here is
//  converted, retrained or redistributed. The weights are under the Apple
//  Machine Learning Research Model licence — research use only — so callers
//  must have the person accept those terms before using this.
//
//  Each package holds one function per input size, all 16:9 landscape
//  (`res_854x480` and so on), and keeps the last frames of a video in its
//  state. A still is one frame with a fresh state. A picture of another shape
//  is fitted whole inside the frame, the margins filled by repeating its edge
//  pixels, and the margins are cut from the result: no part of the picture is
//  cropped away, which a stills tool must not do.
//

import CoreGraphics
import CoreML
import Foundation

public final class DepthProEstimator: @unchecked Sendable {

    /// The two sizes worth offering for stills; L and H+ need 4–18 GB.
    public enum Variant: String, CaseIterable, Sendable {
        /// Depth Pro 2 S, 51 MB.
        case small = "s"
        /// Depth Pro 2 B, 188 MB: sharper, and the more accurate in testing.
        case base = "b"

        /// The package's file name in Apple's repository.
        public var packageName: String { "depthpro2-\(rawValue)_w4.mlpackage" }
    }

    /// The input sizes Apple's packages hold, smallest first.
    public static let sizes: [DepthInput.Size] = [
        .init(width: 640, height: 360), .init(width: 854, height: 480), .init(width: 896, height: 512),
        .init(width: 1138, height: 640), .init(width: 1280, height: 720),
    ]

    /// The packages' own default size.
    public static let defaultSize = DepthInput.Size(width: 854, height: 480)

    public let url: URL
    public let size: DepthInput.Size
    private let model: MLModel

    /// Loads a package (`.mlpackage`, compiled once beside it, or a compiled `.mlmodelc`) at one of ``sizes``.
    public init(contentsOf url: URL, size: DepthInput.Size = DepthProEstimator.defaultSize) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else { throw DepthEstimatorError.modelNotFound(url.path) }
        guard Self.sizes.contains(size) else {
            throw DepthEstimatorError.sizeUnsupported("Depth Pro 2 runs at \(Self.sizes.map { "\($0.width)x\($0.height)" }.joined(separator: ", ")); not \(size.width)x\(size.height)")
        }
        self.url = url
        self.size = size
        let compiled = try await Self.compiled(url)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndGPU   // Apple's own setting; the Neural Engine was no faster in testing
        configuration.functionName = "res_\(size.width)x\(size.height)"
        do { model = try await MLModel.load(contentsOf: compiled, configuration: configuration) } catch {
            throw DepthEstimatorError.modelUnavailable("could not load \(url.lastPathComponent) at \(size.width)x\(size.height): \(error)")
        }
    }

    /// A `.mlpackage` compiled once to `<name>.mlmodelc` beside it (recompiled when the package is newer).
    static func compiled(_ url: URL) async throws -> URL {
        guard url.pathExtension == "mlpackage" else { return url }
        let target = url.deletingPathExtension().appendingPathExtension("mlmodelc")
        let fm = FileManager.default
        func modified(_ u: URL) -> Date? { (try? fm.attributesOfItem(atPath: u.path)[.modificationDate]) as? Date }
        if let built = modified(target), let source = modified(url), built >= source { return target }
        do {
            let temporary = try await MLModel.compileModel(at: url)
            try? fm.removeItem(at: target)
            try fm.moveItem(at: temporary, to: target)
            return target
        } catch {
            throw DepthEstimatorError.modelUnavailable("could not compile \(url.lastPathComponent): \(error)")
        }
    }

    /// How a picture sits inside the model's frame: fitted whole, centred.
    struct Placement: Equatable {
        let x: Int, y: Int, width: Int, height: Int
        /// Whether the picture filled the frame (its shape was the frame's, within a pixel).
        var exact: Bool
    }

    static func placement(width: Int, height: Int, in frame: DepthInput.Size) -> Placement {
        let scale = min(Double(frame.width) / Double(width), Double(frame.height) / Double(height))
        let w = max(1, min(frame.width, Int((Double(width) * scale).rounded())))
        let h = max(1, min(frame.height, Int((Double(height) * scale).rounded())))
        // 854x480 is not exactly 16:9: a picture within a pixel of the frame fills it.
        if frame.width - w <= 1 && frame.height - h <= 1 {
            return Placement(x: 0, y: 0, width: frame.width, height: frame.height, exact: true)
        }
        return Placement(x: (frame.width - w) / 2, y: (frame.height - h) / 2, width: w, height: h,
                         exact: frame.width - w <= 1 && frame.height - h <= 1)
    }

    /// Inverse depth at the picture's own size: larger is nearer, 0 is infinitely far.
    /// `exact` is false when the picture was not 16:9 and was fitted inside the frame.
    public func depth(rgb: [UInt8], width: Int, height: Int) async throws -> (map: DepthMap, exact: Bool) {
        let place = Self.placement(width: width, height: height, in: size)
        // The picture at its fitted size, by the same cubic resize the other engine uses.
        let fitted = Resample.cubic(rgb.map(Double.init), width: width, height: height, channels: 3,
                                    toWidth: place.width, toHeight: place.height)
        let frame = try MLMultiArray(shape: [1, 3, NSNumber(value: size.height), NSNumber(value: size.width)], dataType: .float16)
        frame.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            let cs = strides[1], ys = strides[2], xs = strides[3]
            for y in 0..<size.height {
                // Margins repeat the nearest edge pixel.
                let sy = min(place.height - 1, max(0, y - place.y))
                for x in 0..<size.width {
                    let sx = min(place.width - 1, max(0, x - place.x))
                    let p = (sy * place.width + sx) * 3
                    for c in 0..<3 {
                        buffer[c * cs + y * ys + x * xs] = Float16(min(1, max(0, fitted[p + c] / 255)))
                    }
                }
            }
        }
        let state = model.makeState()
        let input = try MLDictionaryFeatureProvider(dictionary: ["frame": MLFeatureValue(multiArray: frame)])
        let output: MLFeatureProvider
        do { output = try await model.prediction(from: input, using: state) } catch {
            throw DepthEstimatorError.modelUnavailable("inference failed: \(error)")
        }
        guard let inverse = output.featureValue(for: "inverse_depth")?.multiArrayValue else {
            throw DepthEstimatorError.modelUnavailable("the model returned no inverse_depth")
        }
        // The picture's own region of the result, then up to its own size.
        var region = [Float](repeating: 0, count: place.width * place.height)
        inverse.withUnsafeBufferPointer(ofType: Float16.self) { buffer in
            let strides = inverse.strides.map(\.intValue)
            let ys = strides[strides.count - 2], xs = strides[strides.count - 1]
            for y in 0..<place.height {
                for x in 0..<place.width {
                    region[y * place.width + x] = Float(buffer[(y + place.y) * ys + (x + place.x) * xs])
                }
            }
        }
        let full = Resample.bilinearAlignCorners(region, width: place.width, height: place.height, toWidth: width, toHeight: height)
        return (DepthMap(width: width, height: height, values: full, inputSize: size), place.exact)
    }

    public func depth(of image: CGImage) async throws -> (map: DepthMap, exact: Bool) {
        guard let rgb = DepthInput.rgb(of: image) else { throw DepthEstimatorError.imageUnreadable("CGImage") }
        return try await depth(rgb: rgb.pixels, width: rgb.width, height: rgb.height)
    }

    public func depth(contentsOf url: URL) async throws -> (map: DepthMap, exact: Bool) {
        let rgb = try DepthInput.rgb(contentsOf: url)
        return try await depth(rgb: rgb.pixels, width: rgb.width, height: rgb.height)
    }
}
