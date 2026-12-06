import AVFoundation
import Observation

/// Plays one segment of the source file, so a transcript line can be checked by ear.
@Observable
final class SegmentPlayer {
    private(set) var playingID: Int?
    @ObservationIgnored private var player: AVPlayer?
    @ObservationIgnored private var playerURL: URL?
    @ObservationIgnored private var stopTask: Task<Void, Never>?

    func toggle(_ segment: TranscriptSegment, in url: URL) {
        if playingID == segment.id { return stop() }
        stop()
        if playerURL != url {
            player = AVPlayer(url: url) // AVPlayer also opens video files (MP4, MOV); only their sound plays
            playerURL = url
        }
        guard let player else { return }
        player.seek(to: CMTime(seconds: segment.start, preferredTimescale: 600),
                    toleranceBefore: .zero, toleranceAfter: .zero)
        player.play()
        playingID = segment.id
        stopTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(segment.end - segment.start))
            guard !Task.isCancelled else { return }
            self?.stop()
        }
    }

    func stop() {
        stopTask?.cancel()
        player?.pause()
        playingID = nil
    }
}
