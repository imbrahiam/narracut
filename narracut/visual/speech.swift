import Foundation
import Vision

struct Line: Codable {
    let text: String
    let box: [Int]
    let confidence: Float
}
var result = [[Line]]()
for path in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { exit(1) }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US","es-ES"]
    try VNImageRequestHandler(cgImage: image).perform([request])
    let w = CGFloat(image.width), h = CGFloat(image.height)
    result.append((request.results ?? []).compactMap { obs in
        guard let candidate = obs.topCandidates(1).first else { return nil }
        let b = obs.boundingBox
        let box = [Int(floor(b.minX*w)), Int(floor((1-b.maxY)*h)), Int(ceil(b.maxX*w)), Int(ceil((1-b.minY)*h))]
        return Line(text: candidate.string, box: box, confidence: candidate.confidence)
    })
}
FileHandle.standardOutput.write(try JSONEncoder().encode(result))
