// Build with swiftc -O vision.swift -o vision. One base64 screenshot per line.
// Coordinates refer to the supplied raster, with (0,0) at its top left.
import Foundation
import Vision

private struct Hit: Encodable {
    let text: String
    let x, y, w, h: Double
}

private let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["en-US", "zh-Hans"]
request.usesLanguageCorrection = false
private let encoder = JSONEncoder()

private func readFrame(_ line: String) throws -> Data {
    guard let data = Data(base64Encoded: line), !data.isEmpty else {
        return Data("[]".utf8)
    }
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    let hits: [Hit] = (request.results ?? []).compactMap { observation in
        guard let text = observation.topCandidates(1).first?.string else { return nil }
        let box = observation.boundingBox.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        guard !box.isEmpty else { return nil }
        return Hit(text: text, x: box.minX, y: 1 - box.maxY, w: box.width, h: box.height)
    }
    return try encoder.encode(hits)
}

while let line = readLine() {
    autoreleasepool {
        var result: Data
        do {
            result = try readFrame(line)
        } catch {
            // Keep protocol alignment without logging screenshots or recognized text.
            FileHandle.standardError.write(Data("Vision OCR failed for one frame\n".utf8))
            result = Data("[]".utf8)
        }
        result.append(0x0A)
        FileHandle.standardOutput.write(result)
    }
}
