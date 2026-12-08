//
//  DepthProTests.swift
//  DepthEstimatorTests
//
//  Depth Pro 2's frame fitting, and — when DEPTHPRO_MODEL names a package —
//  a real run: the map has depth in it, and a picture that is not 16:9 keeps
//  every edge (the margins are cut, not the picture).
//

import CoreGraphics
import Foundation
import Testing
@testable import DepthEstimator

struct DepthProTests {

    @Test("pictures are fitted whole inside the 16:9 frame, centred")
    func placement() {
        let frame = DepthProEstimator.defaultSize
        #expect(DepthProEstimator.placement(width: 1920, height: 1080, in: frame)
                == .init(x: 0, y: 0, width: 854, height: 480, exact: true))
        let square = DepthProEstimator.placement(width: 1000, height: 1000, in: frame)
        #expect(square.width == 480 && square.height == 480 && square.x == 187 && square.y == 0 && !square.exact)
        let portrait = DepthProEstimator.placement(width: 1080, height: 1920, in: frame)
        #expect(portrait.height == 480 && portrait.width == 270 && portrait.y == 0 && !portrait.exact)
        let wide = DepthProEstimator.placement(width: 3000, height: 1000, in: frame)
        #expect(wide.width == 854 && wide.height == 285 && wide.x == 0 && !wide.exact)
    }

    static let model = ProcessInfo.processInfo.environment["DEPTHPRO_MODEL"]

    @Test("a real picture gives a map at its own size with depth in it", .enabled(if: model != nil))
    func run() async throws {
        let estimator = try await DepthProEstimator(contentsOf: URL(fileURLWithPath: Self.model!))
        // Near at the bottom, far at the top: a ground plane in grey ramps.
        let width = 600, height = 800
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height { for x in 0..<width {
            let v = UInt8(40 + 180 * y / height), check = ((x / 40 + y / (8 + y / 20)) % 2 == 0) ? 0 : 30
            let i = (y * width + x) * 3
            rgb[i] = v &+ UInt8(check); rgb[i + 1] = v; rgb[i + 2] = v
        } }
        let (map, exact) = try await estimator.depth(rgb: rgb, width: width, height: height)
        #expect(map.width == width && map.height == height && !exact)
        #expect(map.maximum > map.minimum)
        #expect(map.values.allSatisfy { $0.isFinite })
    }
}
