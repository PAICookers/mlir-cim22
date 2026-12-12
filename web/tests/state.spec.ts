import { expect, test, type Route } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/cim-layers", (route) => route.fulfill({ json: [] }));
});

const ready = {
  runtime: "usb",
  usb_config: {
    vendor_id: 1204,
    product_id: 241,
    bulk_in_endpoint: 129,
    bulk_out_endpoint: 1,
  },
  id: "fixture",
  status: "ready",
  weights: "/model/weights.pt",
  dataset: "/model/test",
  total: 1,
  completed: 0,
  compiled: true,
  compile_seconds: 1,
  error: null,
  eta_seconds: null,
  cancel_requested: false,
  classes: ["0"],
  rows: [],
  totals: {
    original: { correct: 0, accuracy: null, seconds: 0 },
    cim: { correct: 0, accuracy: null, seconds: 0 },
  },
};

test("a delayed action response cannot replace a newer SSE state", async ({
  page,
}) => {
  // Control SSE delivery independently of HTTP response order, without a model.
  await page.addInitScript(() => {
    const streams = new Set<{
      onmessage?: (event: MessageEvent) => void;
    }>();
    window.EventSource = class {
      onopen?: (event: Event) => void;
      onmessage?: (event: MessageEvent) => void;
      constructor(url: string | URL) {
        if (String(url) === "/api/events") streams.add(this);
        queueMicrotask(() => this.onopen?.(new Event("open")));
      }
      close() {
        streams.delete(this);
      }
    } as unknown as typeof EventSource;
    window.addEventListener("test:snapshot", (event) => {
      const data = JSON.stringify((event as CustomEvent).detail);
      for (const stream of streams) {
        stream.onmessage?.(new MessageEvent("message", { data }));
      }
    });
  });
  await page.route("**/api/defaults", (route) =>
    route.fulfill({ json: { weights: ready.weights, dataset: ready.dataset } }),
  );
  await page.route("**/api/state", (route) =>
    route.fulfill({ json: { task: ready } }),
  );
  let action: Route | undefined;
  await page.route("**/api/action", (route) => {
    action = route;
  });
  await page.goto("/");
  await expect(page.getByText("本地服务已连接")).toBeVisible();
  await page.evaluate((task) => {
    window.dispatchEvent(
      new CustomEvent("test:snapshot", { detail: { task } }),
    );
  }, ready);
  await page.getByRole("button", { name: "开始测试", exact: true }).click();
  await expect.poll(() => !!action).toBe(true);
  await page.evaluate(
    (task) => {
      window.dispatchEvent(
        new CustomEvent("test:snapshot", { detail: { task } }),
      );
    },
    { ...ready, status: "completed", completed: 1 },
  );
  await expect(page.getByText("已完成", { exact: true })).toBeVisible();
  await action!.fulfill({ json: { task: { ...ready, status: "running" } } });
  // Enabled means the delayed request has finished and React rendered its state.
  await expect(
    page.getByRole("button", { name: "更换输入 / 新建测试" }),
  ).toBeEnabled();
  await expect(page.getByText("已完成", { exact: true })).toBeVisible();
});

for (const [framework, title] of [
  ["tensorflow", "TensorFlow"],
  ["jax", "JAX"],
]) {
  test(`${title} starts the fixed example with simulator by default`, async ({
    page,
  }) => {
    await page.addInitScript(() => {
      const streams = new Set<{
        onopen?: (event: Event) => void;
        onmessage?: (event: MessageEvent) => void;
      }>();
      window.EventSource = class {
        onopen?: (event: Event) => void;
        onmessage?: (event: MessageEvent) => void;
        constructor(url: string | URL) {
          if (String(url) === "/api/examples/events") streams.add(this);
          queueMicrotask(() => this.onopen?.(new Event("open")));
        }
        close() {
          streams.delete(this);
        }
      } as unknown as typeof EventSource;
      window.addEventListener("test:example-snapshot", (event) => {
        const data = JSON.stringify((event as CustomEvent).detail);
        for (const stream of streams) {
          stream.onmessage?.(new MessageEvent("message", { data }));
        }
      });
    });
    let payload: unknown;
    await page.route("**/api/examples/run", async (route) => {
      payload = route.request().postDataJSON();
      await route.fulfill({
        json: {
          task: {
            framework,
            runtime: "simulator",
            status: "starting",
          },
        },
      });
    });
    await page.goto("/");
    await page.getByRole("button", { name: title, exact: true }).click();
    await expect(page).toHaveURL(new RegExp(`#${framework}$`));
    await expect(
      page.getByRole("heading", { name: `${title} 编译验证` }),
    ).toBeVisible();
    await expect(page.getByText("软件仿真", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "编译验证" }).click();
    await expect
      .poll(() => payload)
      .toEqual({ framework, runtime: "simulator" });
    const fullLog =
      "first output\n" +
      "logged output\n".repeat(2000) +
      `ImportError: ${framework} is not installed`;
    await page.evaluate(
      (task) => {
        window.dispatchEvent(
          new CustomEvent("test:example-snapshot", { detail: { task } }),
        );
      },
      {
        framework,
        runtime: "simulator",
        status: "interrupted",
        log_text: fullLog,
      },
    );
    await expect(page.locator("pre")).toHaveText(fullLog);
  });
}

test("framework verification exposes the USB configuration", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const streams = new Set<{ onopen?: (event: Event) => void }>();
    window.EventSource = class {
      onopen?: (event: Event) => void;
      constructor() {
        streams.add(this);
        queueMicrotask(() => this.onopen?.(new Event("open")));
      }
      close() {
        streams.delete(this);
      }
    } as unknown as typeof EventSource;
  });
  let payload: Record<string, unknown> | undefined;
  await page.route("**/api/examples/run", async (route) => {
    payload = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({
      json: {
        task: { framework: "tensorflow", runtime: "usb", status: "starting" },
      },
    });
  });
  await page.goto("/#tensorflow");
  await page.getByRole("button", { name: "CIM 板卡" }).click();
  await expect(page.getByText("板卡配置", { exact: true })).toBeVisible();
  const frequency = page.getByLabel("目标频率（MHz）");
  await frequency.fill("25.5");
  await page.getByRole("button", { name: "编译验证" }).click();
  await expect(frequency).toBeFocused();
  expect(payload).toBeUndefined();
  await frequency.fill("24");
  await page.getByRole("button", { name: "编译验证" }).click();
  await expect.poll(() => payload?.runtime).toBe("usb");
  expect(payload?.usb_config).toMatchObject({
    clock_frequency_mhz: 24,
    vendor_id: 1204,
    product_id: 241,
    bulk_in_endpoint: 129,
    bulk_out_endpoint: 1,
  });
});

test("DVS defaults and reimport draft survive same-task SSE", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const streams = new Set<{ onmessage?: (event: MessageEvent) => void }>();
    window.EventSource = class {
      onopen?: (event: Event) => void;
      onmessage?: (event: MessageEvent) => void;
      constructor(url: string | URL) {
        if (String(url) === "/api/events") streams.add(this);
        queueMicrotask(() => this.onopen?.(new Event("open")));
      }
      close() {
        streams.delete(this);
      }
    } as unknown as typeof EventSource;
    window.addEventListener("test:snapshot", (event) => {
      for (const stream of streams)
        stream.onmessage?.(
          new MessageEvent("message", {
            data: JSON.stringify((event as CustomEvent).detail),
          }),
        );
    });
  });
  await page.route("**/api/defaults", (route) =>
    route.fulfill({
      json: {
        weights: "/moved/weights.pt",
        dataset: "/moved/test",
        cim_layers: ["head"],
      },
    }),
  );
  await page.route("**/api/cim-layers", (route) =>
    route.fulfill({
      json: [
        {
          name: "second",
          type: "Linear",
          input_shape: [32, 1, 4],
          output_shape: [32, 1, 11],
          weight_shape: [11, 4],
        },
        {
          name: "head",
          type: "Linear",
          input_shape: [32, 1, 4],
          output_shape: [32, 1, 11],
          weight_shape: [11, 4],
        },
      ],
    }),
  );
  const bodies: unknown[] = [];
  await page.route("**/api/import", async (route) => {
    bodies.push(route.request().postDataJSON());
    await route.fulfill({ json: { task: ready } });
  });
  await page.goto("/#dvs");
  await expect(
    page.getByText("CIM 板卡时钟未配置", { exact: true }),
  ).toBeVisible();
  const mode = page.getByRole("checkbox", {
    name: "仅将选定叶子层部署到 CIM，其余层在 CPU 执行",
  });
  await expect(mode).toBeChecked();
  await expect(
    page.getByRole("checkbox", { name: /head Linear/ }),
  ).toBeChecked();
  await page.getByRole("checkbox", { name: /second Linear/ }).check();
  await expect(
    page.getByRole("checkbox", { name: /head Linear/ }),
  ).toBeChecked();
  await page.getByRole("button", { name: "导入模型与测试集" }).click();
  await expect.poll(() => bodies.length).toBe(1);
  expect(bodies[0]).toMatchObject({
    cim_layers: ["head", "second"],
    usb_config: { vendor_id: 1204, product_id: 241 },
  });
  await page.evaluate(
    (task) =>
      window.dispatchEvent(
        new CustomEvent("test:snapshot", { detail: { task } }),
      ),
    {
      ...ready,
      id: "minimal-usb",
      usb_config: {
        vendor_id: 1204,
        product_id: 241,
        bulk_in_endpoint: 129,
        bulk_out_endpoint: 1,
      },
      cim_layers: ["head"],
      execution_mode: "hybrid",
    },
  );
  await page.getByRole("button", { name: "更换输入 / 新建测试" }).click();
  await expect(page.getByLabel("启动", { exact: true })).toHaveValue("20");
  await mode.uncheck();
  await page.getByLabel("计算", { exact: true }).fill("10");
  await expect(page.getByLabel("目标频率（MHz）")).toBeEnabled();
  await page.getByLabel("PLL 串口").fill(" COM5 ");
  const frequency = page.getByLabel("目标频率（MHz）");
  await frequency.fill("25.5");
  expect(
    await frequency.evaluate(
      (input: HTMLInputElement) => input.validity.stepMismatch,
    ),
  ).toBe(true);
  await page.getByRole("button", { name: "导入模型与测试集" }).click();
  expect(bodies).toHaveLength(1);
  await frequency.fill("25");
  await page.evaluate(
    (task) =>
      window.dispatchEvent(
        new CustomEvent("test:snapshot", { detail: { task } }),
      ),
    {
      ...ready,
      id: "minimal-usb",
      cim_layers: ["head"],
      execution_mode: "hybrid",
    },
  );
  await expect(mode).not.toBeChecked();
  await expect(
    page.getByRole("button", { name: "导入模型与测试集" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "导入模型与测试集" }).click();
  await expect.poll(() => bodies.length).toBe(2);
  expect(bodies[1]).toMatchObject({
    weights: "/moved/weights.pt",
    dataset: "/moved/test",
    cim_layers: null,
    usb_config: {
      pll_port: "COM5",
      clock_frequency_mhz: 25,
      timing: { work_delay_ms: 10 },
    },
  });
  for (const [boardClock, label] of [
    [{ status: "configuring" }, "正在配置 CIM 板卡时钟…"],
    [{ status: "configured", frequency_mhz: 24 }, "CIM 板卡时钟 24 MHz"],
    [{ status: "unknown" }, "CIM 板卡当前频率未知"],
    [{ status: "failed" }, "CIM 板卡时钟配置失败"],
  ] as const) {
    await page.evaluate(
      (task) =>
        window.dispatchEvent(
          new CustomEvent("test:snapshot", { detail: { task } }),
        ),
      { ...ready, id: "minimal-usb", board_clock: boardClock },
    );
    await expect(page.getByText(label, { exact: true })).toBeVisible();
  }
});

test("DVS layer discovery errors stay visible without crashing", async ({
  page,
}) => {
  await page.route("**/api/cim-layers", (route) =>
    route.fulfill({ status: 409, json: { detail: "候选层读取失败" } }),
  );
  await page.goto("/#dvs");
  await expect(page.getByRole("alert")).toContainText("候选层读取失败");
  await expect(
    page.getByRole("heading", { name: "DVS 模型编译与执行" }),
  ).toBeVisible();
});

test("DVS shows board execution controls for the current USB task", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const streams = new Set<{ onmessage?: (event: MessageEvent) => void }>();
    window.EventSource = class {
      onopen?: (event: Event) => void;
      onmessage?: (event: MessageEvent) => void;
      constructor(url: string | URL) {
        if (String(url) === "/api/events") streams.add(this);
        queueMicrotask(() => this.onopen?.(new Event("open")));
      }
      close() {
        streams.delete(this);
      }
    } as unknown as typeof EventSource;
    window.addEventListener("test:snapshot", (event) => {
      for (const stream of streams)
        stream.onmessage?.(
          new MessageEvent("message", {
            data: JSON.stringify((event as CustomEvent).detail),
          }),
        );
    });
  });
  await page.route("**/api/defaults", (route) =>
    route.fulfill({ json: { weights: ready.weights, dataset: ready.dataset } }),
  );
  await page.goto("/#dvs");
  await expect(page.getByText("板卡配置", { exact: true })).toBeVisible();
  await page.evaluate(
    (task) =>
      window.dispatchEvent(
        new CustomEvent("test:snapshot", { detail: { task } }),
      ),
    { ...ready, status: "compiling", compiled: false, total: 288 },
  );
  await expect(page.getByRole("button", { name: "编译中" })).toBeDisabled();
  await expect(page.getByText("编译中", { exact: true })).toHaveCount(1);
  await expect(page.getByText("/ 288 已完成", { exact: true })).toBeVisible();
  await page.evaluate(
    (task) =>
      window.dispatchEvent(
        new CustomEvent("test:snapshot", { detail: { task } }),
      ),
    ready,
  );
  await expect(page.getByRole("status")).toHaveText("CIM 板卡时钟未配置");
  await expect(
    page.getByRole("button", { name: "运行一个样本", exact: true }),
  ).toBeEnabled();
  await expect(
    page.getByRole("button", { name: "开始测试", exact: true }),
  ).toBeEnabled();
  await expect(
    page.getByRole("heading", { name: "CIM 板卡", exact: true }),
  ).toBeVisible();
});
